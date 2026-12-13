"""Tests for the webcam-preview stream on the Webots side (no Webots needed)."""

from __future__ import annotations

import socket
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "controllers" / "vigil_robot_listener"))
sys.path.insert(0, str(HERE.parent / "liveness"))

from preview_protocol import (  # noqa: E402
    HEADER_SIZE,
    MAGIC,
    MAX_PAYLOAD,
    FrameBuffer,
    jpeg_dimensions,
    pack_frame,
    valid_preview_jpeg,
)
from tcp_server import NonBlockingServer  # noqa: E402


def jpeg(w: int = 160, h: int = 120, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    assert ok
    return buf.tobytes()


class FrameBufferTests(unittest.TestCase):
    def test_single_frame(self) -> None:
        fb = FrameBuffer()
        self.assertEqual(fb.feed(pack_frame(b"abc")), [b"abc"])

    def test_partial_header_and_payload_across_reads(self) -> None:
        fb, data = FrameBuffer(), pack_frame(b"x" * 100)
        out = []
        for i in range(0, len(data), 7):  # 7-byte dribbles split every boundary
            out += fb.feed(data[i:i + 7])
        self.assertEqual(out, [b"x" * 100])

    def test_multiple_frames_in_one_chunk(self) -> None:
        fb = FrameBuffer()
        self.assertEqual(fb.feed(pack_frame(b"a") + pack_frame(b"bb") + pack_frame(b"ccc")),
                         [b"a", b"bb", b"ccc"])

    def test_garbage_prefix_resyncs(self) -> None:
        fb = FrameBuffer()
        out = fb.feed(b"\x00\x01junkVG" + pack_frame(b"ok"))
        self.assertEqual(out, [b"ok"])
        self.assertGreaterEqual(fb.resyncs, 1)

    def test_garbage_between_frames(self) -> None:
        fb = FrameBuffer()
        out = fb.feed(pack_frame(b"one") + b"\xff\xd8\x00\x00" + pack_frame(b"two"))
        self.assertEqual(out, [b"one", b"two"])

    def test_oversized_length_rejected_then_recovers(self) -> None:
        fb = FrameBuffer(max_payload=1000)
        bad = MAGIC + (10**9).to_bytes(4, "big") + b"zzzz"
        out = fb.feed(bad + pack_frame(b"good"))
        self.assertEqual(out, [b"good"])

    def test_zero_length_rejected(self) -> None:
        fb = FrameBuffer()
        self.assertEqual(fb.feed(MAGIC + (0).to_bytes(4, "big") + pack_frame(b"k")), [b"k"])

    def test_pure_garbage_does_not_grow_buffer(self) -> None:
        fb = FrameBuffer()
        for _ in range(200):
            fb.feed(b"\x42" * 1000)
        self.assertLess(len(fb._buf), 10)

    def test_reset_drops_partial_frame(self) -> None:
        fb = FrameBuffer()
        fb.feed(pack_frame(b"x" * 50)[:20])
        fb.reset()
        self.assertEqual(fb.feed(pack_frame(b"y")), [b"y"])

    def test_header_constants(self) -> None:
        self.assertEqual(HEADER_SIZE, 8)
        self.assertEqual(pack_frame(b"ab")[:4], b"VGPV")
        self.assertEqual(MAX_PAYLOAD, 64 * 1024)


class JpegCheckTests(unittest.TestCase):
    def test_real_jpeg_dimensions(self) -> None:
        self.assertEqual(jpeg_dimensions(jpeg(160, 120)), (160, 120))
        self.assertEqual(valid_preview_jpeg(jpeg(160, 120)), (160, 120))
        self.assertEqual(valid_preview_jpeg(jpeg(64, 48)), (64, 48))

    def test_truncated_jpeg_rejected(self) -> None:
        j = jpeg()
        self.assertIsNone(valid_preview_jpeg(j[: len(j) // 2]))
        self.assertIsNone(valid_preview_jpeg(j[:-2]))  # EOI missing

    def test_not_a_jpeg_rejected(self) -> None:
        for bad in (b"", b"\xff", b"hello world", b"\x89PNG\r\n\x1a\n" + b"0" * 50,
                    b"\xff\xd8\xff\xd9", b"\xff\xd8" + b"\x00" * 30 + b"\xff\xd9"):
            self.assertIsNone(valid_preview_jpeg(bad), bad[:12])

    def test_implausible_size_rejected(self) -> None:
        self.assertIsNone(valid_preview_jpeg(jpeg(640, 480)))  # bigger than the Display
        self.assertIsNone(valid_preview_jpeg(jpeg(4, 4)))

    def test_segment_with_bad_length_does_not_loop_forever(self) -> None:
        self.assertIsNone(jpeg_dimensions(b"\xff\xd8\xff\xe0\x00\x00" + b"\x00" * 20))


class SenderCompatTests(unittest.TestCase):
    def test_liveness_sender_frames_decode(self) -> None:
        from webots_preview_sender import encode_preview_jpeg, pack_preview_frame

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :320] = (0, 200, 0)
        j = encode_preview_jpeg(frame)
        self.assertEqual(valid_preview_jpeg(j), (160, 120))
        self.assertEqual(pack_preview_frame(j), pack_frame(j))
        self.assertEqual(FrameBuffer().feed(pack_preview_frame(j)), [j])


def wait_for(cond, timeout=2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logs: list[str] = []
        self.connects = 0
        self.port = free_port()

        def on_connect():
            self.connects += 1

        self.srv = NonBlockingServer("127.0.0.1", self.port, name="t", log=self.logs.append,
                                     bind_retry_s=0.0, on_connect=on_connect)
        self.addCleanup(self.srv.close)
        self.srv.poll()  # binds

    def collect(self, until_bytes: int, timeout=2.0) -> bytes:
        got = b""
        end = time.monotonic() + timeout
        while len(got) < until_bytes and time.monotonic() < end:
            got += b"".join(self.srv.poll())
            time.sleep(0.005)
        return got

    def test_poll_never_blocks_without_client(self) -> None:
        self.assertTrue(self.srv.listening)
        t0 = time.perf_counter()
        for _ in range(1000):
            self.srv.poll()
        self.assertLess(time.perf_counter() - t0, 0.5)

    def test_receives_data_and_partial_writes(self) -> None:
        c = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(c.close)
        c.sendall(b"abc")
        time.sleep(0.05)
        c.sendall(b"def")
        self.assertEqual(self.collect(6), b"abcdef")

    def test_disconnect_then_reconnect(self) -> None:
        c = socket.create_connection(("127.0.0.1", self.port))
        c.sendall(b"one")
        self.assertEqual(self.collect(3), b"one")
        c.close()
        self.assertTrue(wait_for(lambda: (self.srv.poll(), not self.srv.client_connected)[1]))
        c2 = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(c2.close)
        c2.sendall(b"two")
        self.assertEqual(self.collect(3), b"two")
        self.assertEqual(self.connects, 2)

    def test_new_connection_replaces_old(self) -> None:
        a = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(a.close)
        a.sendall(b"A")
        self.collect(1)
        b = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(b.close)
        time.sleep(0.05)
        b.sendall(b"B")
        self.assertEqual(self.collect(1), b"B")
        self.assertTrue(any("replaced" in m for m in self.logs))

    def test_busy_port_reports_error_then_binds_when_free(self) -> None:
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        srv = NonBlockingServer("127.0.0.1", port, name="busy", log=self.logs.append, bind_retry_s=0.0)
        self.addCleanup(srv.close)
        srv.poll()
        self.assertFalse(srv.listening)
        self.assertTrue(srv.bind_error)
        blocker.close()
        self.assertTrue(wait_for(lambda: (srv.poll(), srv.listening)[1]))
        self.assertIsNone(srv.bind_error)

    def test_preview_stream_end_to_end_with_resync_after_bad_data(self) -> None:
        c = socket.create_connection(("127.0.0.1", self.port))
        self.addCleanup(c.close)
        good1, good2 = jpeg(seed=1), jpeg(seed=2)
        c.sendall(pack_frame(good1) + b"\x00garbage" + pack_frame(good2[: len(good2) // 2]))
        c.sendall(pack_frame(good2))
        fb, frames = FrameBuffer(), []
        end = time.monotonic() + 2
        while len(frames) < 3 and time.monotonic() < end:
            for chunk in self.srv.poll():
                frames += fb.feed(chunk)
            time.sleep(0.01)
        valid = [f for f in frames if valid_preview_jpeg(f)]
        self.assertEqual(valid, [good1, good2])  # truncated one is ignored


if __name__ == "__main__":
    unittest.main()
