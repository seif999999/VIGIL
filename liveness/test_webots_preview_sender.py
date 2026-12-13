"""Webots webcam-preview sender (fake socket) + runner integration (flag off / no listener)."""

from __future__ import annotations

import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from webots_preview_sender import (
    DEFAULT_PREVIEW_PORT,
    MAGIC,
    PreviewTap,
    WebotsPreviewSender,
    encode_preview_jpeg,
    pack_preview_frame,
)


class FakeSock:
    def __init__(self, fail_send: bool = False) -> None:
        self.chunks: list[bytes] = []
        self.closed = False
        self.fail_send = fail_send

    def settimeout(self, t) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        if self.fail_send:
            raise BrokenPipeError("gone")
        self.chunks.append(data)

    def close(self) -> None:
        self.closed = True


class Factory:
    def __init__(self, socks=None, refuse=False, delay=0.0) -> None:
        self.socks, self.refuse, self.delay = list(socks or []), refuse, delay
        self.calls = 0
        self.made: list[FakeSock] = []

    def __call__(self, host, port, timeout):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.refuse:
            raise ConnectionRefusedError
        s = self.socks.pop(0) if self.socks else FakeSock()
        self.made.append(s)
        return s


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def frame(v: int = 0) -> np.ndarray:
    return np.full((480, 640, 3), v, dtype=np.uint8)


def wait_for(cond, timeout=2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


class SenderTests(unittest.TestCase):
    def make(self, **kw) -> WebotsPreviewSender:
        s = WebotsPreviewSender("127.0.0.1", 5021, **kw)
        self.addCleanup(s.close)
        return s

    def test_default_port_and_framing(self) -> None:
        self.assertEqual(DEFAULT_PREVIEW_PORT, 5021)
        self.assertEqual(pack_preview_frame(b"ab"), MAGIC + (2).to_bytes(4, "big") + b"ab")

    def test_encode_gives_160x120_jpeg(self) -> None:
        import cv2

        j = encode_preview_jpeg(frame(90))
        self.assertTrue(j.startswith(b"\xff\xd8") and j.endswith(b"\xff\xd9"))
        img = cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape[:2], (120, 160))

    def test_encode_never_raises(self) -> None:
        self.assertIsNone(encode_preview_jpeg(None))
        self.assertIsNone(encode_preview_jpeg("not an image"))

    def test_sends_framed_jpeg(self) -> None:
        f = Factory()
        s = self.make(socket_factory=f)
        self.assertTrue(s.offer(frame(10)))
        self.assertTrue(wait_for(lambda: s.sent == 1))
        data = f.made[0].chunks[0]
        self.assertEqual(data[:4], MAGIC)
        n = int.from_bytes(data[4:8], "big")
        self.assertEqual(len(data), 8 + n)
        self.assertTrue(data[8:].startswith(b"\xff\xd8"))

    def test_rate_limited_to_fps(self) -> None:
        clock = Clock()
        s = self.make(socket_factory=Factory(), clock=clock, fps=5.0)
        self.assertTrue(s.offer(frame()))
        for _ in range(50):  # same instant: all refused
            self.assertFalse(s.offer(frame()))
        clock.t += 0.19
        self.assertFalse(s.offer(frame()))
        clock.t += 0.02
        self.assertTrue(s.offer(frame()))

    def test_offer_copies_frame(self) -> None:
        seen = []
        s = self.make(socket_factory=Factory(), encoder=lambda fr: (seen.append(fr.copy()) or b"\xff\xd8x\xff\xd9"))
        f = frame(7)
        s.offer(f)
        f[:] = 200  # backend reuses its buffer
        self.assertTrue(wait_for(lambda: s.sent == 1))
        self.assertEqual(int(seen[0][0, 0, 0]), 7)

    def test_no_listener_drops_without_raising_or_blocking(self) -> None:
        f = Factory(refuse=True)
        s = self.make(socket_factory=f)
        t0 = time.perf_counter()
        for i in range(20):
            s.offer(frame(i))
            time.sleep(0.0)
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertTrue(wait_for(lambda: s.dropped >= 1))
        self.assertEqual(s.sent, 0)
        self.assertFalse(s.connected)

    def test_reconnect_is_rate_limited(self) -> None:
        clock = Clock()
        f = Factory(refuse=True)
        s = self.make(socket_factory=f, clock=clock, fps=1000.0, reconnect_interval_s=2.0)
        for _ in range(5):
            s.offer(frame())
            clock.t += 0.01
            time.sleep(0.02)
        self.assertEqual(f.calls, 1)  # back-off, not a connect storm
        clock.t += 3.0
        f.refuse = False
        s.offer(frame())
        self.assertTrue(wait_for(lambda: s.sent == 1))

    def test_send_failure_drops_frame_and_reconnects_later(self) -> None:
        clock = Clock()
        f = Factory(socks=[FakeSock(fail_send=True), FakeSock()])
        s = self.make(socket_factory=f, clock=clock, fps=1000.0, reconnect_interval_s=2.0)
        s.offer(frame())
        self.assertTrue(wait_for(lambda: s.dropped == 1))
        self.assertTrue(f.made[0].closed)
        clock.t += 3.0
        s.offer(frame())
        self.assertTrue(wait_for(lambda: s.sent == 1))

    def test_slow_connect_does_not_block_offer(self) -> None:
        s = self.make(socket_factory=Factory(refuse=True, delay=0.4), fps=1000.0)
        t0 = time.perf_counter()
        for _ in range(100):
            s.offer(frame())
        self.assertLess(time.perf_counter() - t0, 0.5)

    def test_encoder_exception_is_contained(self) -> None:
        def boom(_f):
            raise RuntimeError("encode blew up")

        s = self.make(socket_factory=Factory(), encoder=boom, fps=1000.0)
        s.offer(frame())
        self.assertTrue(wait_for(lambda: s.dropped >= 1))
        s.offer(frame())  # worker still alive
        time.sleep(0.05)

    def test_offer_bad_input_never_raises(self) -> None:
        s = self.make(socket_factory=Factory())
        self.assertFalse(s.offer(None))
        self.assertFalse(s.offer(object()))

    def test_offer_after_close_is_noop(self) -> None:
        s = WebotsPreviewSender("h", 1, socket_factory=Factory())
        s.close()
        self.assertFalse(s.offer(frame()))


class TapTests(unittest.TestCase):
    def test_read_returns_exact_result_and_offers(self) -> None:
        cap = MagicMock()
        fr = frame(3)
        cap.read.return_value = (True, fr)
        sender = MagicMock()
        tap = PreviewTap(cap, sender)
        ok, out = tap.read()
        self.assertTrue(ok)
        self.assertIs(out, fr)
        sender.offer.assert_called_once_with(fr)

    def test_failed_read_not_offered(self) -> None:
        cap = MagicMock()
        cap.read.return_value = (False, None)
        sender = MagicMock()
        self.assertEqual(PreviewTap(cap, sender).read(), (False, None))
        sender.offer.assert_not_called()

    def test_sender_exception_does_not_affect_read(self) -> None:
        cap = MagicMock()
        fr = frame()
        cap.read.return_value = (True, fr)
        sender = MagicMock()
        sender.offer.side_effect = RuntimeError("boom")
        self.assertIs(PreviewTap(cap, sender).read()[1], fr)

    def test_unwrap_and_offer(self) -> None:
        cap = MagicMock()
        sender = MagicMock()
        tap = PreviewTap(cap, sender)
        self.assertIs(tap.unwrap(), cap)
        fr = frame()
        tap.offer(fr)
        sender.offer.assert_called_once_with(fr)
        sender.offer.side_effect = RuntimeError("boom")
        tap.offer(fr)  # never raises
        tap.offer(None)

    def test_wrapped_latest_reader_is_seen_through(self) -> None:
        """Regression 11-11: C1 crashed with --webots-preview (3-tuple read)."""
        from research_e2e_perf import LatestFrameReader, read_fresh_frame

        src = MagicMock()
        src.read.return_value = (True, frame())
        reader = LatestFrameReader(src)
        try:
            tap = PreviewTap(reader, MagicMock())
            base = tap.unwrap() if hasattr(tap, "unwrap") else tap
            self.assertIsInstance(base, LatestFrameReader)
            ok, fr, seq, _new = read_fresh_frame(base, 0, wait=True)
            self.assertTrue(ok)
            self.assertIsNotNone(fr)
        finally:
            reader.release() if hasattr(reader, "release") else None

    def test_delegates_other_attributes(self) -> None:
        cap = MagicMock()
        cap.get.return_value = 42
        tap = PreviewTap(cap, MagicMock())
        self.assertEqual(tap.get(1), 42)
        tap.release()
        cap.release.assert_called_once()


class RunnerIntegrationTests(unittest.TestCase):
    """run_session end-to-end (mocked camera/models) with the flag off / no listener."""

    class _StubDisplayLoop:
        def __init__(self, **kwargs):
            pass

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def suspend(self) -> None:
            return None

        def resume(self) -> None:
            return None

        def publish(self, snap) -> None:
            return None

    def _args(self, **extra):
        from research_e2e_decision import IDENTITY_AGG_MIN

        base = dict(
            enrollment_db=MagicMock(), camera=0, min_interval_ms=0.0, no_tts=True,
            attempt_log_dir=None,
            c1_timeout_ms=18000.0, c1_baseline_ms=700.0, c1_hold_ms=400.0,
            c1_post_speech_pause_s=0.0, facenet_window_agg=IDENTITY_AGG_MIN,
            facenet_diag_opencv=False, facenet_diag_capture_dir=None,
            facenet_diag_capture_mode="suspect",
        )
        base.update(extra)
        return SimpleNamespace(**base)

    def _run(self, args, n_reads: int = 40):
        import live_research_e2e_auth as mod
        from live_runtime import InterruptFlag

        interrupt = InterruptFlag()
        shared = np.zeros((240, 320, 3), dtype=np.uint8)
        reads = {"n": 0}
        t_start = time.perf_counter()

        def read():
            reads["n"] += 1
            # LatestFrameReader pulls in a background thread; allow preview time to send.
            if reads["n"] >= n_reads and (time.perf_counter() - t_start) >= 0.35:
                interrupt.set()
            return True, shared

        fake_cap = MagicMock()
        fake_cap.read.side_effect = read
        det = SimpleNamespace(face_count=0, decision=SimpleNamespace(value="NO_FACE"), faces=())
        detector = MagicMock()
        detector.detect.return_value = det
        pipeline = MagicMock()
        pipeline.enrollments = {"identities": {"Seif": {"embeddings": [[0.1] * 128]}}}
        pipeline.enrollment_index = {"matrices": {}, "display_names": {}}
        pipeline.warm_up.return_value = {"fasnet_init_ms": 1.0, "facenet_init_ms": 1.0}
        created: list[WebotsPreviewSender] = []

        def spy(*a, **k):
            inst = WebotsPreviewSender(*a, **k)
            created.append(inst)
            return inst

        enroll_db = {"identities": {"Seif": {"embeddings": [[0.1] * 128], "display_name": "Seif"}}}
        with (
            patch.object(mod, "create_scrfd_detector", return_value=detector),
            patch.object(mod, "FriendAuthPipeline", return_value=pipeline),
            patch.object(mod, "load_live_enrollments", return_value=enroll_db),
            patch.object(mod, "identity_embedding_count", return_value=1),
            patch.object(mod, "_open_camera", return_value=fake_cap),
            patch.object(mod.cv2, "namedWindow"),
            patch.object(mod.cv2, "imshow"),
            patch.object(mod.cv2, "destroyAllWindows"),
            patch.object(mod, "poll_key_code", return_value=-1),
            patch.object(mod, "preview_window_closed", return_value=False),
            patch.object(mod, "frame_is_usable", return_value=True),
            patch.object(mod, "ResearchDisplayLoop", self._StubDisplayLoop),
            patch.object(mod, "WebotsPreviewSender", side_effect=spy) as ctor,
        ):
            t0 = time.perf_counter()
            args.pad_backend = 'fasnet'  # legacy fake-model runner path
            code = mod.run_session(args, interrupt)
            elapsed = time.perf_counter() - t0
        return code, reads["n"], created, ctor, elapsed

    def test_flag_off_creates_no_preview_sender(self) -> None:
        code, reads, created, ctor, _ = self._run(self._args())
        self.assertEqual(code, 0)
        self.assertGreaterEqual(reads, 40)
        ctor.assert_not_called()
        self.assertEqual(created, [])

    def test_flag_on_with_nothing_listening_runs_normally(self) -> None:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens here
        code, reads, created, ctor, elapsed = self._run(
            self._args(webots_preview=True, webots_preview_port=port)
        )
        self.assertEqual(code, 0)
        self.assertGreaterEqual(reads, 40)
        self.assertEqual(len(created), 1)
        self.assertEqual((created[0].host, created[0].port), ("127.0.0.1", port))
        self.assertEqual(created[0].sent, 0)
        self.assertFalse(created[0].connected)
        self.assertLess(elapsed, 10.0)

    def test_flag_on_streams_to_a_real_listener(self) -> None:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        got = bytearray()

        def serve():
            c, _ = srv.accept()
            c.settimeout(3.0)
            try:
                while True:
                    d = c.recv(65536)
                    if not d:
                        break
                    got.extend(d)
            except OSError:
                pass
            c.close()

        th = threading.Thread(target=serve, daemon=True)
        th.start()
        self.addCleanup(srv.close)
        code, *_ = self._run(self._args(webots_preview=True, webots_preview_port=port), n_reads=60)
        th.join(5)
        self.assertEqual(code, 0)
        self.assertTrue(bytes(got).startswith(MAGIC))

    def test_parser_defaults_off(self) -> None:
        from live_research_e2e_auth import build_arg_parser

        a = build_arg_parser().parse_args([])
        self.assertFalse(a.webots_preview)
        self.assertEqual(a.webots_preview_port, 5021)
        b = build_arg_parser().parse_args(["--webots-preview", "--webots-preview-port", "6001"])
        self.assertTrue(b.webots_preview)
        self.assertEqual(b.webots_preview_port, 6001)


if __name__ == "__main__":
    unittest.main()
