"""Optional session timing (--profile) and latest-frame camera reader for research E2E."""

from __future__ import annotations

import statistics
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Iterator

CAMERA_STALL_TIMEOUT_S = 1.0


def unpack_camera_read(result: tuple[Any, ...]) -> tuple[bool, Any, int]:
    """``LatestFrameReader.read()`` returns three values; plain captures return two."""
    if len(result) >= 3:
        ok, frame, seq = result[0], result[1], result[2]
        return bool(ok), frame, int(seq or 0)
    ok, frame = result[0], result[1]
    return bool(ok), frame, 0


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
        "enroll_detect",
        "enroll_pad",
        "enroll_embed",
    )

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._auth_eval_times: list[float] = []
        self._display_times: list[float] = []
        self._dup_reads = 0
        self._read_count = 0
        self._stale_seq_skips = 0
        self._last_fp: bytes | None = None
        self._last_read_seq: int | None = None
        self._clock: Callable[[], float] = time.perf_counter
        self._auth_window_active = False
        self._enroll_accepted = 0
        self._enroll_evals = 0
        self._tts_start_ms: list[float] = []
        self._tts_total_ms: list[float] = []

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

    def set_auth_window_active(self, active: bool) -> None:
        if self.enabled:
            self._auth_window_active = bool(active)

    def note_auth_eval_frame(self) -> None:
        if self.enabled and self._auth_window_active:
            self._auth_eval_times.append(self._clock())

    def note_eval_frame(self) -> None:
        """Backward compat alias for auth-window eval ticks."""
        self.note_auth_eval_frame()

    def note_display_frame(self) -> None:
        if self.enabled:
            self._display_times.append(self._clock())

    def note_enroll_eval(self, *, accepted: bool) -> None:
        if not self.enabled:
            return
        self._enroll_evals += 1
        if accepted:
            self._enroll_accepted += 1

    def note_tts_phrase(self, *, start_ms: float, total_ms: float) -> None:
        if not self.enabled:
            return
        self._tts_start_ms.append(float(start_ms))
        self._tts_total_ms.append(float(total_ms))

    def note_camera_frame(self, frame: Any, *, seq: int | None = None) -> None:
        if not self.enabled or frame is None:
            return
        self._read_count += 1
        if seq is not None:
            if self._last_read_seq is not None and int(seq) <= int(self._last_read_seq):
                self._stale_seq_skips += 1
            self._last_read_seq = int(seq)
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
        eval_hz = self._rate_hz(self._auth_eval_times)
        disp_hz = self._rate_hz(self._display_times)
        dup_pct = (
            100.0 * self._dup_reads / self._read_count if self._read_count else 0.0
        )
        lines.append(
            f"[PROFILE] eval_fps~{eval_hz:.1f} (auth windows only) "
            f"display_fps~{disp_hz:.1f} "
            f"camera_dup_reads={self._dup_reads}/{self._read_count} ({dup_pct:.0f}%) "
            f"stale_seq_skips={self._stale_seq_skips}"
        )
        if self._enroll_evals:
            rate = 100.0 * self._enroll_accepted / max(1, self._enroll_evals)
            lines.append(
                f"[PROFILE] enroll_accept_rate={rate:.0f}% "
                f"({self._enroll_accepted}/{self._enroll_evals})"
            )
        if self._tts_start_ms:
            lines.append(
                f"[PROFILE] tts_start_ms med={statistics.median(self._tts_start_ms):.0f} "
                f"tts_total_ms med={statistics.median(self._tts_total_ms):.0f} "
                f"n={len(self._tts_start_ms)}"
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
        self._seq = 0
        self._stop = threading.Event()
        if not self._halted():
            ok0, frame0 = self._cap.read()
            if ok0 and frame0 is not None:
                self._ok = True
                self._frame = frame0
                self._seq = 1
        self._thread = threading.Thread(
            target=self._loop, name="latest-frame-reader", daemon=True
        )
        self._thread.start()

    @property
    def sequence(self) -> int:
        with self._lock:
            return int(self._seq)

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
                if getattr(self._cap, "end_of_stream", False) is True:
                    with self._lock:
                        self._ok, self._frame = False, None
                    return
                if self._session_stop is not None and self._session_stop.wait(0.005):
                    break
                time.sleep(0.005)
                continue
            with self._lock:
                self._ok = True
                self._frame = frame
                self._seq += 1

    def read(self) -> tuple[bool, Any, int]:
        with self._lock:
            if self._frame is None:
                return False, None, 0
            frame = self._frame.copy()
            ok = self._ok
            seq = int(self._seq)
        if self._profiler is not None:
            self._profiler.note_camera_frame(frame, seq=seq)
        return ok, frame, seq

    def wait_for_new_frame(
        self,
        after_seq: int,
        *,
        interrupt_check: Callable[[], bool] | None = None,
        timeout_s: float = CAMERA_STALL_TIMEOUT_S,
    ) -> tuple[bool, Any, int]:
        """Block until ``sequence > after_seq``, interrupt, or camera stall."""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        warned = False
        while not self._halted():
            if getattr(self._cap, "end_of_stream", False) is True:
                return False, None, after_seq
            if interrupt_check is not None and interrupt_check():
                return False, None, after_seq
            with self._lock:
                seq = int(self._seq)
                if seq > after_seq and self._frame is not None:
                    frame = self._frame.copy()
                    ok = self._ok
                    if self._profiler is not None:
                        self._profiler.note_camera_frame(frame, seq=seq)
                    return ok, frame, seq
            if time.monotonic() >= deadline:
                if not warned:
                    print(
                        f"[WARN] camera stalled: no new frame for {timeout_s:.1f}s "
                        f"(sequence still {after_seq})",
                        file=sys.stderr,
                    )
                    warned = True
                return False, None, after_seq
            if self._session_stop is not None and self._session_stop.wait(0.005):
                break
            time.sleep(0.005)
        return False, None, after_seq

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        rel = getattr(self._cap, "release", None)
        if callable(rel):
            rel()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cap, name)


def read_fresh_frame(
    reader: LatestFrameReader,
    last_seq: int,
    *,
    interrupt_check: Callable[[], bool] | None = None,
    wait: bool = False,
) -> tuple[bool, Any, int, bool]:
    """
    Return ``(ok, frame, seq, is_new)``.

    When ``wait`` is False and the sequence has not advanced, returns ``is_new=False``
    without blocking (silent skip for callers).
    """
    if wait:
        ok, frame, seq = reader.wait_for_new_frame(
            last_seq, interrupt_check=interrupt_check
        )
        is_new = bool(ok and frame is not None and seq > last_seq)
        return ok, frame, seq, is_new
    ok, frame, seq = reader.read()
    if not ok or frame is None:
        return False, None, last_seq, False
    if seq <= last_seq:
        return ok, frame, seq, False
    return ok, frame, seq, True
