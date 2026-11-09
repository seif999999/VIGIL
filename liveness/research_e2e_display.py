"""Decoupled camera display for research E2E (HUD from latest eval snapshot)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from research_e2e_pad import FrozenPadWindowBuffer


@dataclass
class HudSnapshot:
    """Latest evaluation + HUD inputs (attempt/pad_buf are live shared objects)."""

    attempt: Any
    pad_buf: FrozenPadWindowBuffer
    perf_now: float
    face_decision: str
    face_count: int
    live_distance: float | None
    live_recognized: bool | None
    live_matched_name: str | None
    box_xyxy: tuple[int, int, int, int] | None
    camera_state: str
    debug: bool


class ResearchDisplayLoop:
    """
    Background thread: read newest camera frame, draw HUD from published snapshot, imshow.

    Evaluation stays on the main thread at the same cadence; only presentation is decoupled.
    Suspend during Challenge 1 / enrollment loops that own imshow themselves.
    """

    def __init__(
        self,
        *,
        cap: Any,
        window: str,
        draw_hud_fn: Callable[..., None],
        poll_key_fn: Callable[[int], int],
        on_key: Callable[[int], None] | None = None,
        preview_closed_fn: Callable[[str], bool] | None = None,
        on_frame_shown: Callable[[], None] | None = None,
        stop_event: Any | None = None,
    ) -> None:
        self._cap = cap
        self._window = window
        self._draw_hud = draw_hud_fn
        self._poll_key = poll_key_fn
        self._on_key = on_key
        self._preview_closed = preview_closed_fn
        self._on_frame_shown = on_frame_shown
        self._session_stop = stop_event
        self._lock = threading.Lock()
        self._snap: HudSnapshot | None = None
        self._stop = threading.Event()
        self._suspend = threading.Event()
        self._ui_closed = False
        self._ui_lock = threading.Lock()
        self._ui_thread_id: int | None = None
        self._thread = threading.Thread(
            target=self._run, name="research-e2e-display", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._ui_closed = True
        self._thread.join(timeout=2.0)

    @property
    def ui_thread_id(self) -> int | None:
        return self._ui_thread_id

    def suspend(self) -> None:
        self._suspend.set()

    def resume(self) -> None:
        self._suspend.clear()

    def publish(self, snap: HudSnapshot) -> None:
        with self._lock:
            self._snap = snap

    def _run(self) -> None:
        import cv2

        import numpy as np

        from session_shutdown import opencv_ui_is_closed

        self._ui_thread_id = threading.get_ident()
        while not self._stop.is_set() and not self._ui_closed:
            if opencv_ui_is_closed():
                break
            if self._session_stop is not None and self._session_stop.is_set():
                self._stop.set()
                break
            if self._suspend.is_set():
                time.sleep(0.01)
                continue
            ok, frame = self._cap.read()
            with self._lock:
                snap = self._snap
            if not ok or frame is None:
                display = np.zeros((480, 640, 3), dtype=np.uint8)
                if snap is not None:
                    self._draw_hud(
                        display,
                        attempt=snap.attempt,
                        pad_buf=snap.pad_buf,
                        perf_now=snap.perf_now,
                        face_decision=snap.face_decision,
                        face_count=snap.face_count,
                        live_distance=snap.live_distance,
                        live_recognized=snap.live_recognized,
                        live_matched_name=snap.live_matched_name,
                        camera_state="waiting_for_frames",
                        debug=snap.debug,
                    )
            else:
                display = frame.copy()
                if snap is not None:
                    if snap.box_xyxy is not None:
                        x1, y1, x2, y2 = snap.box_xyxy
                        color = (
                            (80, 220, 80)
                            if snap.live_recognized
                            else (80, 80, 240)
                        )
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    self._draw_hud(
                        display,
                        attempt=snap.attempt,
                        pad_buf=snap.pad_buf,
                        perf_now=time.perf_counter(),
                        face_decision=snap.face_decision,
                        face_count=snap.face_count,
                        live_distance=snap.live_distance,
                        live_recognized=snap.live_recognized,
                        live_matched_name=snap.live_matched_name,
                        camera_state=snap.camera_state,
                        debug=snap.debug,
                    )
            if self._ui_closed or opencv_ui_is_closed():
                break
            with self._ui_lock:
                if self._ui_closed or opencv_ui_is_closed():
                    break
                cv2.imshow(self._window, display)
                if self._on_frame_shown is not None:
                    self._on_frame_shown()
                key = self._poll_key(1)
            if self._on_key is not None and key != -1:
                self._on_key(key)
            if self._preview_closed is not None and self._preview_closed(self._window):
                if self._on_key is not None:
                    self._on_key(ord("q"))
