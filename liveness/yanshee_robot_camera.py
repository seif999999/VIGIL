"""MJPEG camera capture for Yanshee robots (OpenCV-compatible surface)."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from session_shutdown import ROBOT_STEP_BUDGET_S, interruptible_sleep
from yanshee_http import (
    DEFAULT_ROBOT_RESOLUTION,
    ROBOT_HTTP_TIMEOUT_S,
    YansheeHttpClient,
    make_robot_session,
)


def _decode_jpeg_from_buffer(
    buf: bytearray,
    *,
    stop: threading.Event | None = None,
) -> tuple[Any | None, bool]:
    start = buf.find(b"\xff\xd8")
    if start < 0:
        if len(buf) > 1_000_000:
            del buf[:-256]
        return None, False
    end = buf.find(b"\xff\xd9", start + 2)
    if end < 0:
        return None, False
    chunk = bytes(buf[start : end + 2])
    del buf[: end + 1]
    if stop is not None and stop.is_set():
        return None, False
    frame = cv2.imdecode(np.frombuffer(chunk, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame, frame is not None


# A frame older than this is stale (frozen stream): read() reports no frame so
# callers fail closed (face_lost / window restart) instead of re-scoring it.
MJPEG_STALE_FRAME_S = 1.0
# No new decoded frame for this long while connected -> drop and reconnect.
MJPEG_STALL_RECONNECT_S = 2.0


class _MjpegReader:
    def __init__(
        self,
        url: str,
        *,
        stop: threading.Event,
        session: Any | None = None,
    ) -> None:
        self._url = url
        self._stop = stop
        self._session = session or make_robot_session()
        self._lock = threading.Lock()
        self._frame: Any | None = None
        self._ok = False
        self._frame_t = 0.0
        self._frame_id = 0
        self._stall_warned = False
        self._thread = threading.Thread(
            target=self._loop, name="yanshee-mjpeg-reader", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        buf = bytearray()
        timeout = (ROBOT_HTTP_TIMEOUT_S, ROBOT_HTTP_TIMEOUT_S)
        while not self._stop.is_set():
            try:
                resp = self._session.get(
                    self._url,
                    stream=True,
                    timeout=timeout,
                )
                if resp.status_code != 200:
                    resp.close()
                    if interruptible_sleep(0.2, self._stop):
                        return
                    continue
                connected_t = time.monotonic()
                for chunk in resp.iter_content(chunk_size=2048):
                    if self._stop.is_set():
                        resp.close()
                        return
                    if chunk:
                        buf.extend(chunk)
                        frame, got = _decode_jpeg_from_buffer(buf, stop=self._stop)
                        if got and frame is not None:
                            with self._lock:
                                self._frame = frame
                                self._ok = True
                                self._frame_t = time.monotonic()
                                self._frame_id += 1
                            self._stall_warned = False
                    last_good = max(self._frame_t, connected_t)
                    if time.monotonic() - last_good > MJPEG_STALL_RECONNECT_S:
                        if not self._stall_warned:
                            print("[WARN] Robot camera stream stalled; reconnecting.",
                                  file=sys.stderr, flush=True)
                            self._stall_warned = True
                        buf.clear()
                        break
                resp.close()
            except Exception:  # noqa: BLE001
                if interruptible_sleep(0.2, self._stop):
                    return

    def read_copy(self, after_id: int = -1) -> tuple[bool, Any | None, int]:
        """Return (ok, frame, frame_id); no frame if stale or not newer than ``after_id``."""
        with self._lock:
            if self._frame is None:
                return False, None, 0
            if time.monotonic() - self._frame_t > MJPEG_STALE_FRAME_S:
                return False, None, self._frame_id
            if self._frame_id <= after_id:
                return False, None, self._frame_id
            return self._ok, self._frame.copy(), self._frame_id

    def has_had_frame(self) -> bool:
        with self._lock:
            return self._frame is not None

    def join(self, timeout_s: float = 1.0) -> None:
        self._thread.join(timeout=timeout_s)


class YansheeRobotCapture:
    """``read`` / ``isOpened`` / ``release`` / ``get`` compatible with OpenCV caps."""

    def __init__(
        self,
        stream_url: str,
        *,
        client: YansheeHttpClient,
        opened_stream: bool,
        stop_event: threading.Event | None = None,
        reconnect_attempts: int = 3,
        reconnect_delay_s: float = 0.3,
    ) -> None:
        self.stream_url = stream_url
        self._client = client
        self._opened_stream = opened_stream
        self._reconnect_attempts = max(1, int(reconnect_attempts))
        self._reconnect_delay_s = float(reconnect_delay_s)
        self._stop = stop_event or threading.Event()
        self._released = False
        self._last_id = 0
        self._reader = _MjpegReader(stream_url, stop=self._stop)

    def isOpened(self) -> bool:  # noqa: N802
        return not self._released

    def read(self) -> tuple[bool, Any]:
        if self._released or self._stop.is_set():
            return False, None
        # Each decoded robot frame is returned once; repeats/stale frames read as "no frame",
        # so LatestFrameReader sequence numbers only advance on genuinely new images.
        ok, frame, fid = self._reader.read_copy(self._last_id)
        if ok and frame is not None:
            self._last_id = fid
            return True, frame
        if self._reader.has_had_frame():
            # Not newer yet, or stalled stream: the reader thread reconnects itself.
            return False, None
        if not self._released and not self._stop.is_set():
            if self._reconnect():
                ok, frame, fid = self._reader.read_copy(self._last_id)
                if ok and frame is not None:
                    self._last_id = fid
                    return True, frame
        return False, None

    def _reconnect(self) -> bool:
        for _ in range(self._reconnect_attempts):
            if self._released or self._stop.is_set():
                return False
            if self._opened_stream:
                self._client.open_stream(
                    DEFAULT_ROBOT_RESOLUTION,
                    timeout_s=ROBOT_HTTP_TIMEOUT_S,
                )
                if interruptible_sleep(0.3, self._stop):
                    return False
            if interruptible_sleep(self._reconnect_delay_s, self._stop):
                return False
        return not self._stop.is_set()

    def get(self, prop: int) -> float:
        _ = prop
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        _ = prop, value
        return False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._stop.set()
        self._reader.join(timeout_s=1.0)
        if self._opened_stream:
            self._client.close_stream(timeout_s=min(ROBOT_HTTP_TIMEOUT_S, ROBOT_STEP_BUDGET_S))


def open_yanshee_robot_camera(
    robot_ip: str,
    *,
    resolution: str = DEFAULT_ROBOT_RESOLUTION,
    force: bool = False,
    validate_reads: int = 12,
    min_usable: int = 1,
    settle_s: float = 0.4,
    stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[YansheeRobotCapture, str]:
    """Open robot MJPEG stream; refuse if another client owns it unless ``force``."""
    from live_runtime import frame_is_usable

    client = YansheeHttpClient(robot_ip)
    try:
        client.require_battery_reachable()
    except RuntimeError as exc:
        raise RuntimeError(f"Yanshee API unreachable: {exc}") from exc
    client.log_optional_get("devices/versions", "versions", params={"type": "core"})

    active, existing_url = client.probe_mjpeg_active()
    opened_by_us = False
    if active and not force:
        raise RuntimeError(
            "Robot MJPEG stream already active (another user?). "
            "Pass --robot-force to share the existing stream, or close it on the robot."
        )
    if not active:
        ok, err = client.open_stream(resolution, timeout_s=ROBOT_HTTP_TIMEOUT_S)
        if not ok:
            raise RuntimeError(
                f"POST visions/streams failed for resolution={resolution!r}: {err}"
            )
        opened_by_us = True
        if interruptible_sleep(0.8, stop_event):
            raise RuntimeError("Interrupted while opening robot stream")
    else:
        print(
            "[INFO] Using existing robot MJPEG stream (--robot-force).",
            file=sys.stderr,
        )

    active, url = client.probe_mjpeg_active()
    if not url:
        if opened_by_us:
            client.close_stream(timeout_s=ROBOT_HTTP_TIMEOUT_S)
        raise RuntimeError("Could not verify MJPEG URL on robot port 8000")

    print(f"[INFO] Robot camera stream URL: {url}", file=sys.stderr)
    print(
        "[WARN] Opening the same URL in a browser adds load on the robot "
        "(duplicate MJPEG readers).",
        file=sys.stderr,
    )

    cap = YansheeRobotCapture(
        url,
        client=client,
        opened_stream=opened_by_us,
        stop_event=stop_event,
    )

    deadline = clock() + max(validate_reads * 0.15, 2.0) + settle_s
    ok_reads = 0
    usable = 0
    while clock() < deadline and ok_reads < validate_reads:
        if stop_event is not None and stop_event.is_set():
            cap.release()
            raise RuntimeError("Interrupted during robot camera validation")
        ok, frame = cap.read()
        ok_reads += 1 if ok else 0
        if ok and frame is not None and frame_is_usable(frame):
            usable += 1
            if usable >= min_usable:
                break
        if interruptible_sleep(0.05, stop_event):
            cap.release()
            raise RuntimeError("Interrupted during robot camera validation")

    if usable < min_usable:
        print(
            "[WARN] Robot stream opened but few usable frames in validation window; "
            "runner will wait for frames.",
            file=sys.stderr,
        )

    return cap, url
