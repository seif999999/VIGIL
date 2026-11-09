"""Optional session timing (--profile) and latest-frame camera reader for research E2E."""

from __future__ import annotations

import statistics
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Iterator


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class SessionProfiler:
    """Accumulates per-stage durations (ms) when enabled."""

    STAGES = (
        "camera_read",
        "scrfd",
        "fasnet",
        "facenet",
        "pad_decision",
        "hud_imshow",
        "webots_event",
        "preview_send",
        "console_log",
        "tts",
        "robot_tts",
    )

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._eval_times: list[float] = []
        self._display_times: list[float] = []
        self._dup_reads = 0
        self._read_count = 0
        self._last_fp: bytes | None = None
        self._clock: Callable[[], float] = time.perf_counter

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        t0 = self._clock()
        try:
            yield
        finally:
            self._samples[name].append((self._clock() - t0) * 1000.0)

    def note_eval_frame(self) -> None:
        if self.enabled:
            self._eval_times.append(self._clock())

    def note_display_frame(self) -> None:
        if self.enabled:
            self._display_times.append(self._clock())

    def note_camera_frame(self, frame: Any) -> None:
        if not self.enabled or frame is None:
            return
        self._read_count += 1
        try:
            fp = frame[0, 0, 0].tobytes() + frame[-1, -1, 0].tobytes()
        except Exception:  # noqa: BLE001
            fp = None
        if fp is not None and fp == self._last_fp:
            self._dup_reads += 1
        self._last_fp = fp

    def _rate_hz(self, times: list[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        if span <= 0:
            return 0.0
        return (len(times) - 1) / span

    def report(self) -> str:
        if not self.enabled:
            return "[PROFILE] disabled"
        lines = ["[PROFILE] stage timing (ms): median / p95"]
        for name in self.STAGES:
            vals = sorted(self._samples.get(name, []))
            if not vals:
                continue
            lines.append(
                f"  {name:14s}  med={statistics.median(vals):6.1f}  "
                f"p95={_pct(vals, 0.95):6.1f}  n={len(vals)}"
            )
        eval_hz = self._rate_hz(self._eval_times)
        disp_hz = self._rate_hz(self._display_times)
        dup_pct = (
            100.0 * self._dup_reads / self._read_count if self._read_count else 0.0
        )
        lines.append(
            f"[PROFILE] eval_fps≈{eval_hz:.1f} display_fps≈{disp_hz:.1f} "
            f"camera_dup_reads={self._dup_reads}/{self._read_count} ({dup_pct:.0f}%)"
        )
        return "\n".join(lines)


class LatestFrameReader:
    """Background reader: ``read()`` returns the newest frame only (drops backlog)."""

    def __init__(
        self,
        cap: Any,
        *,
        profiler: SessionProfiler | None = None,
        stop_event: Any | None = None,
    ) -> None:
        self._cap = cap
        self._profiler = profiler
        self._session_stop = stop_event
        self._lock = threading.Lock()
        self._frame: Any = None
        self._ok = False
        self._stop = threading.Event()
        if not self._halted():
            ok0, frame0 = self._cap.read()
            if ok0 and frame0 is not None:
                self._ok = True
                self._frame = frame0
        self._thread = threading.Thread(
            target=self._loop, name="latest-frame-reader", daemon=True
        )
        self._thread.start()

    def _halted(self) -> bool:
        if self._stop.is_set():
            return True
        if self._session_stop is not None and self._session_stop.is_set():
            return True
        return False

    def _loop(self) -> None:
        while not self._halted():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self._session_stop is not None and self._session_stop.wait(0.005):
                    break
                time.sleep(0.005)
                continue
            with self._lock:
                self._ok = True
                self._frame = frame

    def read(self) -> tuple[bool, Any]:
        with self._lock:
            if self._frame is None:
                return False, None
            frame = self._frame.copy()
            ok = self._ok
        if self._profiler is not None:
            self._profiler.note_camera_frame(frame)
        return ok, frame

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        rel = getattr(self._cap, "release", None)
        if callable(rel):
            rel()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cap, name)
