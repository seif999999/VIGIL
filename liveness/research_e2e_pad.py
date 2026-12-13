"""Frozen FasNet temporal PAD for LOCAL RESEARCH end-to-end testing.

Reuses offline ``decide_median_real`` (5s / median REAL-class mass / 0.99 (auth) / 0.85 /
min_valid=5). Does not change default live authentication or activate production
thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
import math
import os
import statistics
import threading
import time

from analyze_fasnet_temporal_aggregation import (
    WindowDecision,
    decide_median_real,
    min_valid_for_window,
)

# Frozen research PAD (offline continuity / sliding studies).
FROZEN_PAD_WINDOW_S = 5.0
# Enrollment per-frame PAD check stays at 0.95 (live_enrollment.py).
FROZEN_PAD_REAL_MIN = 0.95
# Authentication window confident-REAL threshold (all modes). Operating point
# chosen by the owner for a stricter system; not calibrated on attack data.
AUTH_PAD_REAL_MIN = 0.99  # Seif 11-12: stricter so C1 has work (was 0.98)
FROZEN_PAD_SPOOF_MIN = 0.85
FROZEN_PAD_MIN_VALID = min_valid_for_window(FROZEN_PAD_WINDOW_S)  # 5
FROZEN_PAD_METHOD = "median_real"
HYPOC_REAL_MIN = 0.157


def select_pad_backend(cli=None):
    backend = cli if cli is not None else os.environ.get('VIGIL_PAD_BACKEND', 'hypoc')
    if backend not in ('hypoc', 'fasnet'):
        raise ValueError('PAD backend must be hypoc or fasnet')
    return backend


def hypoc_real_min():
    value = float(os.environ.get('VIGIL_HYPOC_REAL_MIN', HYPOC_REAL_MIN))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('VIGIL_HYPOC_REAL_MIN must be finite and in [0, 1]')
    return value


class HypOCWorker:
    """One inference thread, one replaceable pending frame; no model imports at import time.

    Result dictionaries belong to the submitting window/capture. Late results can
    never migrate into a new collection. Timestamps always refer to source frames.
    """
    def __init__(self, model_factory=None):
        self.factory = model_factory
        self.condition = threading.Condition()
        self.pending = None
        self.active = None
        self.stopped = False
        self.thread = threading.Thread(target=self._run, name='hypoc-pad', daemon=True)
        self.thread.start()

    def submit(self, frame, bbox_xywh, perf_t, row, scope, callback=None, *, skip_if_busy=False):
        with self.condition:
            if self.stopped:
                return False
            if skip_if_busy and (self.pending is not None or self.active is not None):
                return False
            x, y, w, h = bbox_xywh
            self.pending = (frame.copy(), [x, y, x + w, y + h], perf_t,
                            row, scope, callback)
            self.condition.notify_all()
            return True

    def finish(self, scope, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            while ((self.pending is not None and self.pending[4] is scope)
                   or (self.active is not None and self.active[4] is scope)):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.condition.wait(remaining)
        return True

    def warm(self, timeout=120.0):
        """Load the model now with one dummy frame (scope discarded); returns a status string."""
        import numpy as np
        t0, scope, row = time.perf_counter(), object(), {}
        self.submit(np.zeros((480, 640, 3), np.uint8), (200, 120, 200, 240), 0.0, row, scope)
        done = self.finish(scope, timeout=timeout)
        status = 'ok' if 'pad_hypoc' in row else row.get('pad_hypoc_error') or ('timeout' if not done else 'no score')
        return f'{status} in {(time.perf_counter() - t0) * 1000:.0f} ms'

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join(timeout=1.0)

    def _run(self):
        model = None
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopped or self.pending is not None)
                if self.stopped:
                    return
                item, self.pending = self.pending, None
                self.active = item
            frame, box, stamp, row, scope, callback = item
            try:
                if model is None:
                    if self.factory is None:
                        from pad_extra_models import ExtraPAD
                        model = ExtraPAD('hypoc_oulu_x255')
                    else:
                        model = self.factory()
                score = float(model.score(frame, box))
                if not math.isfinite(score):
                    raise ValueError('Nonfinite Hyp-OC score')
                row.update(pad_hypoc=score, pad_hypoc_perf_t=stamp)
            except Exception as exc:
                row['pad_hypoc_error'] = f'{type(exc).__name__}: {exc}'
            finally:
                try:
                    if callback is not None:
                        callback(dict(row))
                except Exception:
                    pass  # recording is best effort
                finally:
                    with self.condition:
                        self.active = None
                        self.condition.notify_all()


@dataclass
class HypOCPadWindowBuffer:
    window_s: float = FROZEN_PAD_WINDOW_S
    real_min: float = field(default_factory=hypoc_real_min)
    min_valid: int = 3
    frames: list = field(default_factory=list)
    window_t0_perf: float | None = None
    scope: object = field(default_factory=object)

    def reset(self):
        self.frames.clear()
        self.window_t0_perf = None
        self.scope = object()

    def add(self, *, perf_t, eval_row):
        if self.window_t0_perf is None:
            self.window_t0_perf = perf_t
        self.frames.append(eval_row)
        if perf_t - self.window_t0_perf < self.window_s:
            return None
        decision = self.decide_current()
        self.reset()
        return decision

    def decide_current(self):
        frames = list(self.frames)
        scores = [r['pad_hypoc'] for r in frames
                  if r.get('face_decision') == 'FACE_OK'
                  and r.get('pad_hypoc') is not None and math.isfinite(r['pad_hypoc'])]
        median = statistics.median(scores) if scores else None
        state = ('INVALID' if len(scores) < self.min_valid else
                 'REAL' if median >= self.real_min else 'SPOOF')
        return WindowDecision(state, 'median_hypoc', self.window_s, len(frames),
                              len(scores), {}, statistics.mean(scores) if scores else None,
                              median, None, None, None)

    def elapsed_s(self, now):
        return max(0., now - self.window_t0_perf) if self.window_t0_perf is not None else 0.

    def n_frames(self):
        return len(self.frames)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def eval_from_observation(
    *,
    face_decision: str,
    fasnet_native_class: str | None,
    fasnet_real_score_avg: float | None,
    fasnet_spoof_score_combined: float | None,
    fasnet_error: str | None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Shape compatible with offline ``decide_median_real`` / ``is_score_usable``."""
    return {
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "face_decision": face_decision,
        "fasnet_native_class": fasnet_native_class,
        "fasnet_real_score_avg": fasnet_real_score_avg,
        "fasnet_spoof_score_combined": fasnet_spoof_score_combined,
        "fasnet_error": fasnet_error,
        # Identity must not gate PAD (exclude_identity_failures=False default).
        "identity_recognized": None,
        "facenet_error": None,
    }


@dataclass
class FrozenPadWindowBuffer:
    """Non-overlapping wall-clock windows of FasNet observations."""

    window_s: float = FROZEN_PAD_WINDOW_S
    real_min: float = AUTH_PAD_REAL_MIN
    spoof_min: float = FROZEN_PAD_SPOOF_MIN
    min_valid: int = FROZEN_PAD_MIN_VALID
    frames: list[dict[str, Any]] = field(default_factory=list)
    window_t0_perf: float | None = None

    def reset(self) -> None:
        self.frames.clear()
        self.window_t0_perf = None

    def add(
        self,
        *,
        perf_t: float,
        eval_row: dict[str, Any],
    ) -> WindowDecision | None:
        """Append one observation. Return a decision when the window closes."""
        if self.window_t0_perf is None:
            self.window_t0_perf = perf_t
        self.frames.append(eval_row)
        elapsed = perf_t - self.window_t0_perf
        if elapsed < self.window_s:
            return None
        decision = self.decide_current()
        self.reset()
        return decision

    def decide_current(self) -> WindowDecision:
        return decide_median_real(
            list(self.frames),
            self.real_min,
            self.spoof_min,
            window_s=self.window_s,
            min_valid=self.min_valid,
            exclude_identity_failures=False,
        )

    @property
    def progress_s(self) -> float:
        if self.window_t0_perf is None:
            return 0.0
        return 0.0  # caller should pass now; kept for HUD via elapsed()

    def elapsed_s(self, perf_now: float) -> float:
        if self.window_t0_perf is None:
            return 0.0
        return max(0.0, perf_now - self.window_t0_perf)

    def n_frames(self) -> int:
        return len(self.frames)
