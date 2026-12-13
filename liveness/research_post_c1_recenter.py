"""Post-Challenge-1 return-to-center gate (research E2E only).

Confirmed failure mode: after LOOK_LEFT/LOOK_RIGHT succeeds, the live loop
immediately starts a fresh FasNet PAD + FaceNet window while the subject is
still yawed. SCRFD still crops a profile/three-quarter face; DeepFace OpenCV
``extract_faces(..., enforce_detection=False)`` then falls back to the whole
crop with ``confidence <= 0``, which research evidence correctly rejects as
``invalid_deepface_extract``. PAD can still report REAL on the same frames,
so the attempt ends DENY via identity UNAVAILABLE — fail-closed but unusable
for genuine users.

This module does NOT:
  - bypass invalid FaceNet evidence checks
  - change FaceNet / PAD thresholds
  - soften production auth

It only sequences a bounded frontal reacquisition before post-C1 collection.
Yaw limits are SCRFD landmark pose proxies (EMPIRICAL_UNVALIDATED), same
family as Challenge 1 — not FaceNet distance thresholds.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Callable

# Pose proxy band for "facing the camera" after a left/right challenge.
# Tuned against research captures: successful pre-C1 frames often sit near
# |yaw|≈0.07–0.11; LOOK_* deltas use DEFAULT_YAW_DELTA=0.12.
DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW = 0.10
DEFAULT_POST_C1_RECENTER_HOLD_S = 0.75
DEFAULT_POST_C1_RECENTER_TIMEOUT_S = 8.0


class RecenterStatus(str, enum.Enum):
    WAITING = "WAITING"  # no face / pose missing / still turned
    HOLDING = "HOLDING"  # frontal enough; accumulating hold
    READY = "READY"  # hold satisfied → start post-C1 PAD
    TIMEOUT = "TIMEOUT"  # fail closed


@dataclass(frozen=True)
class PostC1RecenterConfig:
    max_abs_yaw: float = DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW
    hold_s: float = DEFAULT_POST_C1_RECENTER_HOLD_S
    timeout_s: float = DEFAULT_POST_C1_RECENTER_TIMEOUT_S
    status: str = "EMPIRICAL_UNVALIDATED_POSE_REACQUIRE"


def pose_is_facing_camera(
    yaw: float | None,
    *,
    max_abs_yaw: float = DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW,
) -> bool:
    """True when a usable SCRFD yaw proxy is within the recenter band."""
    if yaw is None:
        return False
    try:
        return abs(float(yaw)) <= float(max_abs_yaw)
    except (TypeError, ValueError):
        return False


@dataclass
class PostC1RecenterTracker:
    """Clock-driven frontal hold after Challenge 1 gesture OK."""

    config: PostC1RecenterConfig = PostC1RecenterConfig()
    clock: Callable[[], float] = time.perf_counter
    _t0: float | None = None
    _hold_t0: float | None = None

    def start(self) -> None:
        self._t0 = float(self.clock())
        self._hold_t0 = None

    def observe(
        self,
        *,
        face_count: int,
        yaw: float | None,
    ) -> RecenterStatus:
        if self._t0 is None:
            self.start()
        assert self._t0 is not None
        now = float(self.clock())
        if now - self._t0 >= float(self.config.timeout_s):
            return RecenterStatus.TIMEOUT

        facing = (
            int(face_count) == 1
            and pose_is_facing_camera(yaw, max_abs_yaw=self.config.max_abs_yaw)
        )
        if not facing:
            self._hold_t0 = None
            return RecenterStatus.WAITING

        if self._hold_t0 is None:
            self._hold_t0 = now
            return RecenterStatus.HOLDING
        if now - self._hold_t0 >= float(self.config.hold_s):
            return RecenterStatus.READY
        return RecenterStatus.HOLDING

    @property
    def elapsed_s(self) -> float:
        if self._t0 is None:
            return 0.0
        return max(0.0, float(self.clock()) - self._t0)

    @property
    def hold_elapsed_s(self) -> float:
        if self._hold_t0 is None:
            return 0.0
        return max(0.0, float(self.clock()) - self._hold_t0)
