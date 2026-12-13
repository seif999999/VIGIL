"""Optional live webcam preview for the Webots robot display (OFF by default).

Runner = TCP *client*, Webots controller = server (default 127.0.0.1:5021).
Frame format (big endian): b"VGPV" + uint32 payload length + JPEG bytes.

Safety rules (this must never affect authentication):
  * the main loop only calls ``PreviewTap.read`` -> ``offer``: a clock check, and
    at most ~5x/s one frame copy; resizing, JPEG encoding and all socket work
    happen in a daemon thread;
  * every failure (no listener, slow listener, encode error) drops the frame;
  * nothing here reads or changes any decision, threshold or timing.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any, Callable

DEFAULT_PREVIEW_PORT = 5021
MAGIC = b"VGPV"
_HEADER = struct.Struct(">4sI")
PREVIEW_SIZE = (160, 120)
PREVIEW_FPS = 5.0
JPEG_QUALITY = 70

SocketFactory = Callable[[str, int, float], Any]


def _default_socket_factory(host: str, port: int, timeout: float) -> socket.socket:
    return socket.create_connection((host, port), timeout=timeout)


def pack_preview_frame(jpeg: bytes) -> bytes:
    return _HEADER.pack(MAGIC, len(jpeg)) + jpeg


def encode_preview_jpeg(
    frame: Any, size: tuple[int, int] = PREVIEW_SIZE, quality: int = JPEG_QUALITY
) -> bytes | None:
    """Downscale a BGR frame and JPEG-encode it (None on any failure)."""
    try:
        import cv2

        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001
        return None


class WebotsPreviewSender:
    def __init__(
        self,
        host: str,
        port: int = DEFAULT_PREVIEW_PORT,
        *,
        fps: float = PREVIEW_FPS,
        size: tuple[int, int] = PREVIEW_SIZE,
        quality: int = JPEG_QUALITY,
        connect_timeout_s: float = 0.25,
        send_timeout_s: float = 0.25,
        reconnect_interval_s: float = 2.0,
        socket_factory: SocketFactory = _default_socket_factory,
        encoder: Callable[[Any], bytes | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host, self.port = host, int(port)
        self._interval = 1.0 / max(0.1, float(fps))
        self._size, self._quality = size, int(quality)
        self._connect_timeout_s = float(connect_timeout_s)
        self._send_timeout_s = float(send_timeout_s)
        self._reconnect_interval_s = float(reconnect_interval_s)
        self._factory = socket_factory
        self._encoder = encoder or (
            lambda f: encode_preview_jpeg(f, self._size, self._quality)
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: Any = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._sock: Any = None
        self._next_offer = 0.0
        self._next_try = 0.0
        self.offered = 0
        self.sent = 0
        self.dropped = 0
        self._thread = threading.Thread(
            target=self._run, name="webots-preview-sender", daemon=True
        )
        self._thread.start()

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def wrap(self, cap: Any) -> "PreviewTap":
        return PreviewTap(cap, self)

    # -- called from the runner's main loop: must stay trivial ---------------
    def offer(self, frame: Any) -> bool:
        """Rate-limited hand-off of a frame to the worker. Never raises."""
        try:
            now = self._clock()
            if self._stop.is_set() or now < self._next_offer:
                return False
            self._next_offer = now + self._interval
            copy = frame.copy()  # camera buffers may be reused by the backend
            with self._lock:
                self._latest = copy
            self.offered += 1
            self._wake.set()
            return True
        except Exception:  # noqa: BLE001
            return False

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)
        self._close_sock()

    # -- worker -------------------------------------------------------------
    def _close_sock(self) -> None:
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def _ensure_connected(self) -> bool:
        if self._sock is not None:
            return True
        now = self._clock()
        if now < self._next_try:
            return False
        try:
            s = self._factory(self.host, self.port, self._connect_timeout_s)
            try:
                s.settimeout(self._send_timeout_s)
            except Exception:  # noqa: BLE001
                pass
            self._sock = s
            return True
        except Exception:  # noqa: BLE001
            self._next_try = now + self._reconnect_interval_s
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.2)
            self._wake.clear()
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is None:
                continue
            try:
                if not self._ensure_connected():
                    self.dropped += 1  # no listener: skip the encode too
                    continue
                jpeg = self._encoder(frame)
                if not jpeg:
                    self.dropped += 1
                    continue
                try:
                    self._sock.sendall(pack_preview_frame(jpeg))
                    self.sent += 1
                except Exception:  # noqa: BLE001
                    self.dropped += 1
                    self._close_sock()
                    self._next_try = self._clock() + self._reconnect_interval_s
            except Exception:  # noqa: BLE001
                self.dropped += 1


class PreviewTap:
    """Transparent ``cv2.VideoCapture`` wrapper: ``read()`` also offers the frame."""

    def __init__(self, cap: Any, sender: WebotsPreviewSender) -> None:
        self._cap = cap
        self._sender = sender

    def read(self, *args: Any, **kwargs: Any):
        result = self._cap.read(*args, **kwargs)
        try:
            if len(result) >= 3:
                ok, frame = result[0], result[1]
            else:
                ok, frame = result[0], result[1]
            if ok and frame is not None:
                self._sender.offer(frame)
        except Exception:  # noqa: BLE001
            pass
        return result

    def unwrap(self) -> Any:
        """The wrapped capture (e.g. LatestFrameReader for fresh-frame reads)."""
        return self._cap

    def offer(self, frame: Any) -> None:
        """Offer a frame read directly from ``unwrap()``. Never raises."""
        try:
            if frame is not None:
                self._sender.offer(frame)
        except Exception:  # noqa: BLE001
            pass

    def __getattr__(self, name: str) -> Any:  # get/set/release/isOpened/...
        return getattr(self._cap, name)
