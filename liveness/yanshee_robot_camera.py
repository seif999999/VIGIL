"""MJPEG camera capture for Yanshee robots (OpenCV-compatible surface)."""

from __future__ import annotations

import atexit
import sys
import threading
import time
from typing import Any, Callable

import cv2

from yanshee_http import (
    DEFAULT_ROBOT_RESOLUTION,
    YansheeHttpClient,
)


class YansheeRobotCapture:
    """``read`` / ``isOpened`` / ``release`` / ``get`` compatible with OpenCV caps."""

    def __init__(
        self,
        stream_url: str,
        *,
        client: YansheeHttpClient,
        opened_stream: bool,
        reconnect_attempts: int = 5,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        self.stream_url = stream_url
        self._client = client
        self._opened_stream = opened_stream
        self._reconnect_attempts = max(1, int(reconnect_attempts))
        self._reconnect_delay_s = float(reconnect_delay_s)
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._released = False
        self._open_capture()
        self._register_cleanup()

    def _register_cleanup(self) -> None:
        atexit.register(self._atexit_cleanup)

    def _atexit_cleanup(self) -> None:
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass

    def _open_capture(self) -> bool:
        cap = cv2.VideoCapture(self.stream_url)
        if not cap.isOpened():
            return False
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = cap
        return True

    def _reconnect(self) -> bool:
        for _ in range(self._reconnect_attempts):
            if self._released:
                return False
            if self._opened_stream:
                self._client.open_stream(DEFAULT_ROBOT_RESOLUTION)
                time.sleep(0.6)
            if self._open_capture():
                return True
            time.sleep(self._reconnect_delay_s)
        return False

    def isOpened(self) -> bool:  # noqa: N802
        with self._lock:
            return bool(self._cap is not None and self._cap.isOpened())

    def read(self) -> tuple[bool, Any]:
        with self._lock:
            cap = self._cap
        if cap is None or self._released:
            return False, None
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        if self._reconnect():
            with self._lock:
                cap = self._cap
            if cap is not None:
                return cap.read()
        return False, None

    def get(self, prop: int) -> float:
        with self._lock:
            cap = self._cap
        if cap is None:
            return 0.0
        try:
            return float(cap.get(prop))
        except Exception:  # noqa: BLE001
            return 0.0

    def set(self, prop: int, value: float) -> bool:
        with self._lock:
            cap = self._cap
        if cap is None:
            return False
        try:
            return bool(cap.set(prop, value))
        except Exception:  # noqa: BLE001
            return False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        if self._opened_stream:
            self._client.close_stream()


def open_yanshee_robot_camera(
    robot_ip: str,
    *,
    resolution: str = DEFAULT_ROBOT_RESOLUTION,
    force: bool = False,
    validate_reads: int = 12,
    min_usable: int = 1,
    settle_s: float = 0.4,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[YansheeRobotCapture, str]:
    """Open robot MJPEG stream; refuse if another client owns it unless ``force``."""
    from live_runtime import frame_is_usable

    client = YansheeHttpClient(robot_ip)
    if not client.get_versions():
        raise RuntimeError(f"Yanshee API unreachable at {client.base}")

    active, existing_url = client.probe_mjpeg_active()
    opened_by_us = False
    if active and not force:
        raise RuntimeError(
            "Robot MJPEG stream already active (another user?). "
            "Pass --robot-force to share the existing stream, or close it on the robot."
        )
    if not active:
        if not client.open_stream(resolution):
            raise RuntimeError(f"POST visions/streams failed for resolution={resolution!r}")
        opened_by_us = True
        time.sleep(0.8)
    else:
        print(
            "[INFO] Using existing robot MJPEG stream (--robot-force).",
            file=sys.stderr,
        )

    active, url = client.probe_mjpeg_active()
    if not url:
        if opened_by_us:
            client.close_stream()
        raise RuntimeError("Could not verify MJPEG URL on robot port 8000")

    print(f"[INFO] Robot camera stream URL: {url}", file=sys.stderr)
    print(
        "[WARN] Opening the same URL in a browser adds load on the robot "
        "(duplicate MJPEG readers).",
        file=sys.stderr,
    )

    cap = YansheeRobotCapture(url, client=client, opened_stream=opened_by_us)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"VideoCapture could not open {url}")

    deadline = clock() + max(validate_reads * 0.15, 2.0) + settle_s
    ok_reads = 0
    usable = 0
    while clock() < deadline and ok_reads < validate_reads:
        ok, frame = cap.read()
        ok_reads += 1 if ok else 0
        if ok and frame is not None and frame_is_usable(frame):
            usable += 1
            if usable >= min_usable:
                break
        time.sleep(0.05)

    if usable < min_usable:
        print(
            "[WARN] Robot stream opened but few usable frames in validation window; "
            "runner will wait for frames.",
            file=sys.stderr,
        )

    return cap, url
