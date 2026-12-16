"""S2 head-turn rule sets: B2 (paper baseline) vs S2+ (ours) + shadow dual verdicts.

Consumed-frame semantics align with Challenge1Session INSTRUCT / WAIT_MOVE / HOLD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from challenge1_pose import (
    HeadDirection,
    PoseProxies,
    PoseThresholds,
    direction_deltas,
    direction_progress,
)

B2_STEP_TIMEOUT_MS = 10_000.0
PLUS_STEP_TIMEOUT_MS = 18_000.0
SAME_FACE_L2_MAX = 9.0
PLUS_SAME_FACE_EVERY_FRAME = True

REASON_B2_FACE_CHANGED = "b2_face_changed"
REASON_PLUS_FACE_CHANGED = "plus_face_changed"
# 12-14 S2+ (data: 3 robot sessions, see memory vigil-robot-session-2026-12-13):
# a single blink/downward-glance frame reached L2 9.5-10 and denied genuine users; other
# people stayed bad for 5-9 frames. S2+ needs this many consecutive bad frames; B2 keeps 1.
PLUS_SAME_FACE_MIN_CONSECUTIVE = 2
# Rotated print grew the face box 1.38-1.60x during the turn; accepted genuine <= 1.07x.
PLUS_FACE_SCALE_MAX = 1.15
PLUS_FACE_SCALE_BASELINE_FRAMES = 3
# Accepted prints stayed over the limit 4/6/49 frames in a row; genuine never > 2; a single
# jittery detector box (seen on a file source) must not trip the rule.
PLUS_FACE_SCALE_MIN_CONSECUTIVE = 3
REASON_PLUS_FACE_SCALE = "plus_face_scale_jump"
VERDICT_ACCEPT = "ACCEPT"
VERDICT_DENY = "DENY"

_CHALLENGE_PHASES = frozenset({"INSTRUCT", "WAIT_MOVE", "HOLD"})


def parse_rules_flag(value: str | None) -> str:
    v = (value or "plus").strip().lower()
    if v not in ("plus", "baseline"):
        raise ValueError(f"--rules must be 'plus' or 'baseline' (got {value!r})")
    return v


def rules_active_for_mode(auth_mode: str, rules: str) -> bool:
    """B2/B3 / shadow gates for S2 (--mode random) and S3 (random_voice / voice_only)."""
    if rules not in ("plus", "baseline"):
        return False
    return str(auth_mode) in ("random", "random_voice", "voice_only")


def rules_fields_auth_modes() -> frozenset[str]:
    return frozenset({"random", "random_voice", "voice_only"})


def gallery_matrices_for_same_face(
    enrollment_index: Mapping[str, Any] | None,
    enrollments: Mapping[str, Any] | None,
    expected_identity: str | None,
) -> dict[str, np.ndarray]:
    """Gallery NN set: all identities; expected user includes turned_embeddings."""
    base: dict[str, np.ndarray] = {}
    for ident, mat in ((enrollment_index or {}).get("matrices") or {}).items():
        base[str(ident)] = np.asarray(mat, dtype=np.float64)
    if not expected_identity:
        return base
    exp = str(expected_identity)
    rec = ((enrollments or {}).get("identities") or {}).get(exp) or {}
    extras: list[np.ndarray] = []
    turned = rec.get("turned_embeddings") or {}
    for side in ("left", "right"):
        for row in turned.get(side) or []:
            extras.append(np.asarray(row, dtype=np.float64).reshape(-1))
    if not extras:
        return base
    if exp in base:
        merged = np.vstack([base[exp], *extras])
    else:
        merged = np.vstack(extras)
    out = dict(base)
    out[exp] = merged
    return out


def nearest_gallery_identity(
    embedding: np.ndarray,
    matrices: Mapping[str, np.ndarray],
    *,
    metric: str = "l2",
) -> tuple[str | None, float]:
    q = np.asarray(embedding, dtype=np.float64).reshape(-1)
    best_id: str | None = None
    best_d = math.inf
    if metric == "cosine":
        n = float(np.linalg.norm(q))
        if n >= 1e-12:
            q = q / n
    for ident, mat in matrices.items():
        m = np.asarray(mat, dtype=np.float64)
        if metric == "cosine":
            d = float(1.0 - np.max(m @ q))
        else:
            d = float(np.linalg.norm(m - q, axis=1).min())
        if d < best_d:
            best_d, best_id = d, str(ident)
    return best_id, best_d


def same_face_fail_reason(
    embedding: np.ndarray | None,
    *,
    expected_identity: str | None,
    matrices: Mapping[str, np.ndarray],
    reason_b2: str = REASON_B2_FACE_CHANGED,
    reason_plus: str = REASON_PLUS_FACE_CHANGED,
    for_b2: bool,
    same_face_max: float = SAME_FACE_L2_MAX,
    distance_metric: str = "l2",
) -> str | None:
    if embedding is None:
        return None
    if not expected_identity:
        return reason_b2 if for_b2 else reason_plus
    nn_id, nn_l2 = nearest_gallery_identity(
        embedding, matrices, metric=distance_metric
    )
    if nn_id != str(expected_identity) or nn_l2 >= float(same_face_max):
        return reason_b2 if for_b2 else reason_plus
    return None


@dataclass
class C1ConsumedFrame:
    """One observation fed to Challenge1Session during a move step."""

    elapsed_ms: float
    phase: str
    face_count: int
    tracking_ok: bool
    direction: HeadDirection
    baseline: PoseProxies | None
    pose: PoseProxies | None
    embedding: np.ndarray | None = None
    face_wh: tuple[float, float] | None = None  # detector box width/height (px)


@dataclass
class C1StepGestureState:
    direction: HeadDirection
    thresholds: PoseThresholds = field(default_factory=PoseThresholds)
    hold_ms: float = 400.0
    timeout_ms: float = PLUS_STEP_TIMEOUT_MS
    enforce_wrong_direction: bool = True
    hold_started_ms: float | None = None
    hold_done_ms: float | None = None
    saw_motion: bool = False
    timed_out: bool = False
    static_no_move: bool = False
    wrong_direction: bool = False

    def _progress(self, frame: C1ConsumedFrame) -> tuple[float, bool, bool]:
        if frame.baseline is None or frame.pose is None:
            return 0.0, False, False
        d_yaw, d_pitch = direction_deltas(frame.baseline, frame.pose)
        return direction_progress(frame.direction, d_yaw, d_pitch, self.thresholds)

    def observe_motion(self, frame: C1ConsumedFrame) -> None:
        if frame.phase not in _CHALLENGE_PHASES:
            return
        progress, reached, wrong = self._progress(frame)
        if self.enforce_wrong_direction and wrong:
            self.wrong_direction = True
            return
        if progress >= 0.35:
            self.saw_motion = True
        if reached:
            if self.hold_started_ms is None:
                self.hold_started_ms = frame.elapsed_ms
            elif frame.elapsed_ms - self.hold_started_ms >= self.hold_ms:
                self.hold_done_ms = frame.elapsed_ms
        elif self.hold_started_ms is not None:
            self.hold_started_ms = None
        if self.hold_done_ms is None and frame.elapsed_ms >= self.timeout_ms:
            if not self.saw_motion:
                self.static_no_move = True
            else:
                self.timed_out = True

    def gesture_accepted(self) -> bool:
        if self.wrong_direction or self.static_no_move or self.timed_out:
            return False
        return self.hold_done_ms is not None

    def gesture_fail_reason(self) -> str:
        if self.wrong_direction:
            return "wrong_direction"
        if self.static_no_move:
            return "static_no_move"
        if self.timed_out:
            return "timeout"
        if self.hold_done_ms is None:
            return "timeout"
        return "unknown"


@dataclass
class C1DualVerdict:
    verdict_b2: str = VERDICT_DENY
    verdict_b2_reason: str = ""
    verdict_plus: str = VERDICT_DENY
    verdict_plus_reason: str = ""
    plus_first_fail_reason: str = ""
    plus_first_fail_ms: float | None = None


def _shared_challenge_fail(frames: Sequence[C1ConsumedFrame]) -> str | None:
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES:
            continue
        if fr.face_count > 1:
            return "multiple_faces"
        if fr.face_count <= 0 and fr.phase in _CHALLENGE_PHASES:
            return "face_lost"
        if fr.face_count == 1 and not fr.tracking_ok:
            return "tracking_uncertain"
    return None


def _apply_same_face(
    frames: Sequence[C1ConsumedFrame],
    *,
    expected_identity: str | None,
    matrices: Mapping[str, np.ndarray],
    enabled: bool,
) -> tuple[str | None, str | None]:
    if not enabled:
        return None, None
    b2_fail: str | None = None
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES:
            continue
        b2 = same_face_fail_reason(
            fr.embedding,
            expected_identity=expected_identity,
            matrices=matrices,
            for_b2=True,
        )
        if b2:
            b2_fail = b2
            break
    plus_fail, _ms = _plus_same_face_fail(
        frames, expected_identity=expected_identity, matrices=matrices)
    return b2_fail, plus_fail


def _plus_same_face_fail(
    frames: Sequence[C1ConsumedFrame],
    *,
    expected_identity: str | None,
    matrices: Mapping[str, np.ndarray],
    min_consecutive: int = PLUS_SAME_FACE_MIN_CONSECUTIVE,
) -> tuple[str | None, float | None]:
    """S2+: face changed only after min_consecutive bad frames in a row (T004)."""
    run = 0
    need = max(1, int(min_consecutive))
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES:
            continue
        bad = same_face_fail_reason(
            fr.embedding, expected_identity=expected_identity, matrices=matrices, for_b2=False
        )
        run = run + 1 if bad else 0
        if run >= need:
            return bad, fr.elapsed_ms
    return None, None


def _plus_face_scale_fail(frames: Sequence[C1ConsumedFrame]) -> tuple[str | None, float | None]:
    """S2+: deny when the face box grows > PLUS_FACE_SCALE_MAX x its start-of-step size."""
    sized = [fr for fr in frames if fr.phase in _CHALLENGE_PHASES and fr.face_wh
             and fr.face_wh[0] > 0 and fr.face_wh[1] > 0]
    n0 = PLUS_FACE_SCALE_BASELINE_FRAMES
    if len(sized) <= n0:
        return None, None
    w0 = float(np.median([fr.face_wh[0] for fr in sized[:n0]]))
    h0 = float(np.median([fr.face_wh[1] for fr in sized[:n0]]))
    run = 0
    for fr in sized[n0:]:
        over = max(fr.face_wh[0] / w0, fr.face_wh[1] / h0) > PLUS_FACE_SCALE_MAX
        run = run + 1 if over else 0
        if run >= PLUS_FACE_SCALE_MIN_CONSECUTIVE:
            return REASON_PLUS_FACE_SCALE, fr.elapsed_ms
    return None, None


def _first_same_face_fail_ms(
    frames: Sequence[C1ConsumedFrame],
    expected_identity: str | None,
    matrices: Mapping[str, np.ndarray],
) -> float | None:
    return _plus_same_face_fail(
        frames, expected_identity=expected_identity, matrices=matrices)[1]


def verdict_from_step_frames(
    frames: Sequence[C1ConsumedFrame],
    *,
    expected_identity: str | None,
    matrices: Mapping[str, np.ndarray],
    same_face_enabled: bool = PLUS_SAME_FACE_EVERY_FRAME,
    hold_ms: float = 400.0,
    yaw_delta: float = 0.12,
) -> C1DualVerdict:
    """Pure helper for unit tests and offline replay of consumed C1 frames."""
    out = C1DualVerdict()
    if not frames:
        out.verdict_b2_reason = out.verdict_plus_reason = "no_frames"
        return out
    direction = frames[0].direction
    shared = _shared_challenge_fail(frames)
    if shared:
        out.verdict_b2 = out.verdict_plus = VERDICT_DENY
        out.verdict_b2_reason = out.verdict_plus_reason = f"challenge1_failed:{shared}"
        out.plus_first_fail_reason = shared
        return out
    b2_face, plus_face = _apply_same_face(
        frames,
        expected_identity=expected_identity,
        matrices=matrices,
        enabled=same_face_enabled,
    )
    if b2_face:
        out.verdict_b2 = VERDICT_DENY
        out.verdict_b2_reason = f"challenge1_failed:{b2_face}"
    else:
        out.verdict_b2, out.verdict_b2_reason = _gesture_verdict(
            frames,
            direction,
            hold_ms=hold_ms,
            yaw_delta=yaw_delta,
            timeout_ms=B2_STEP_TIMEOUT_MS,
            enforce_wrong=False,
        )
    scale_fail, scale_ms = _plus_face_scale_fail(frames)
    if plus_face:
        out.verdict_plus = VERDICT_DENY
        out.verdict_plus_reason = f"challenge1_failed:{plus_face}"
        out.plus_first_fail_reason = plus_face
    elif scale_fail:
        out.verdict_plus = VERDICT_DENY
        out.verdict_plus_reason = f"challenge1_failed:{scale_fail}"
        out.plus_first_fail_reason = scale_fail
        out.plus_first_fail_ms = scale_ms
    else:
        vp, vr, pfirst, pms = _gesture_verdict_plus(
            frames,
            direction,
            hold_ms=hold_ms,
            yaw_delta=yaw_delta,
        )
        out.verdict_plus, out.verdict_plus_reason = vp, vr
        out.plus_first_fail_reason = pfirst or ""
        out.plus_first_fail_ms = pms
    return out


def _gesture_verdict(
    frames: Sequence[C1ConsumedFrame],
    direction: HeadDirection,
    *,
    hold_ms: float,
    yaw_delta: float,
    timeout_ms: float,
    enforce_wrong: bool,
) -> tuple[str, str]:
    thr = PoseThresholds(yaw_delta=yaw_delta, hold_ms=hold_ms, step_timeout_ms=timeout_ms)
    st = C1StepGestureState(
        direction=direction,
        thresholds=thr,
        hold_ms=hold_ms,
        timeout_ms=timeout_ms,
        enforce_wrong_direction=enforce_wrong,
    )
    for fr in frames:
        if fr.phase in _CHALLENGE_PHASES:
            st.observe_motion(fr)
    if st.gesture_accepted():
        return VERDICT_ACCEPT, "challenge1_b2_ok"
    return VERDICT_DENY, f"challenge1_failed:{st.gesture_fail_reason()}"


def _gesture_verdict_plus(
    frames: Sequence[C1ConsumedFrame],
    direction: HeadDirection,
    *,
    hold_ms: float,
    yaw_delta: float,
) -> tuple[str, str, str, float | None]:
    thr = PoseThresholds(
        yaw_delta=yaw_delta,
        hold_ms=hold_ms,
        step_timeout_ms=PLUS_STEP_TIMEOUT_MS,
    )
    st = C1StepGestureState(
        direction=direction,
        thresholds=thr,
        hold_ms=hold_ms,
        timeout_ms=PLUS_STEP_TIMEOUT_MS,
        enforce_wrong_direction=True,
    )
    plus_first = ""
    plus_first_ms: float | None = None
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES:
            continue
        before_wrong = st.wrong_direction
        st.observe_motion(fr)
        if not plus_first and st.wrong_direction and not before_wrong:
            plus_first = "wrong_direction"
            plus_first_ms = fr.elapsed_ms
    if st.gesture_accepted():
        return VERDICT_ACCEPT, "challenge1_plus_ok", plus_first, plus_first_ms
    fail = st.gesture_fail_reason()
    if not plus_first and fail == "timeout":
        plus_first = "timeout"
        plus_first_ms = max(
            (fr.elapsed_ms for fr in frames if fr.phase in _CHALLENGE_PHASES),
            default=None,
        )
    return VERDICT_DENY, f"challenge1_failed:{fail}", plus_first, plus_first_ms


class C1OnlineVerdictTracker:
    """Incrementally mirror B2 and S2+ turn verdicts from live C1 observations."""

    def __init__(
        self,
        *,
        direction: HeadDirection,
        expected_identity: str | None,
        enrollment_index: Mapping[str, Any] | None,
        enrollments: Mapping[str, Any] | None,
        same_face_enabled: bool = PLUS_SAME_FACE_EVERY_FRAME,
        shadow: bool = False,
        hold_ms: float = 400.0,
        step_timer_t0: float = 0.0,
        clock: Callable[[], float] = float,
        same_face_max: float = SAME_FACE_L2_MAX,
        distance_metric: str = "l2",
        gallery_matrices: Mapping[str, np.ndarray] | None = None,
        disabled_rules: frozenset[str] | None = None,
    ) -> None:
        from research_thesis_rules import (
            plus_enforce_face_scale,
            plus_enforce_wrong_direction,
            plus_same_face_min_consecutive,
        )

        self._disabled = disabled_rules or frozenset()
        self._plus_same_face_min = plus_same_face_min_consecutive(self._disabled)
        self._enforce_wrong = plus_enforce_wrong_direction(self._disabled)
        self._enforce_scale = plus_enforce_face_scale(self._disabled)
        self._direction = direction
        self._expected = expected_identity
        self._same_face_max = float(same_face_max)
        self._distance_metric = str(distance_metric)
        self._matrices = (
            dict(gallery_matrices)
            if gallery_matrices is not None
            else gallery_matrices_for_same_face(
                enrollment_index, enrollments, expected_identity
            )
        )
        self._same_face = same_face_enabled
        self._shadow = shadow
        self._hold_ms = hold_ms
        self._t0 = step_timer_t0
        self._clock = clock
        self._frames: list[C1ConsumedFrame] = []
        self._baseline: PoseProxies | None = None
        self.plus_first_fail_reason = ""
        self.plus_first_fail_ms: float | None = None
        self._plus_bad_run = 0

    def set_baseline(self, baseline: PoseProxies | None) -> None:
        self._baseline = baseline

    def observe(
        self,
        *,
        phase: str,
        face_count: int,
        pose: PoseProxies | None,
        embedding: np.ndarray | None,
        face_wh: tuple[float, float] | None = None,
    ) -> tuple[str | None, str | None]:
        """Returns (b2_abort_reason, plus_abort_reason) for non-shadow live abort."""
        elapsed_ms = max(0.0, (self._clock() - self._t0) * 1000.0)
        tracking_ok = pose is not None
        fr = C1ConsumedFrame(
            elapsed_ms=elapsed_ms,
            phase=str(phase),
            face_count=int(face_count),
            tracking_ok=tracking_ok,
            direction=self._direction,
            baseline=self._baseline,
            pose=pose,
            embedding=embedding,
            face_wh=face_wh,
        )
        self._frames.append(fr)
        shared = _shared_challenge_fail([fr])
        b2_abort = plus_abort = None
        if shared:
            b2_abort = plus_abort = f"challenge1_failed:{shared}"
            return b2_abort, plus_abort
        # 12-14: S2+ rules (wrong direction, face scale) are tracked on every frame, also
        # when the same-face check fails on it (before, an early return skipped them).
        if phase in _CHALLENGE_PHASES:
            self._track_plus_only(fr)
        if self._same_face:
            b2 = same_face_fail_reason(
                embedding,
                expected_identity=self._expected,
                matrices=self._matrices,
                for_b2=True,
                same_face_max=self._same_face_max,
                distance_metric=self._distance_metric,
            )
            pl = same_face_fail_reason(
                embedding,
                expected_identity=self._expected,
                matrices=self._matrices,
                for_b2=False,
                same_face_max=self._same_face_max,
                distance_metric=self._distance_metric,
            )
            self._plus_bad_run = self._plus_bad_run + 1 if pl else 0
            if b2:
                b2_abort = f"challenge1_failed:{b2}"
            if pl and self._plus_bad_run >= self._plus_same_face_min:
                plus_abort = f"challenge1_failed:{pl}"
            if b2_abort or plus_abort:
                return b2_abort, plus_abort
        return None, None

    def _track_plus_only(self, fr: C1ConsumedFrame) -> None:
        if self.plus_first_fail_reason:
            return
        if not self._enforce_scale and not self._enforce_wrong:
            return
        scale, scale_ms = _plus_face_scale_fail(self._frames) if self._enforce_scale else (None, None)
        if scale:
            self.plus_first_fail_reason = scale
            self.plus_first_fail_ms = scale_ms
            return
        thr = PoseThresholds(step_timeout_ms=PLUS_STEP_TIMEOUT_MS)
        if fr.baseline is None or fr.pose is None:
            return
        d_yaw, d_pitch = direction_deltas(fr.baseline, fr.pose)
        _progress, _reached, wrong = direction_progress(
            fr.direction, d_yaw, d_pitch, thr
        )
        if wrong and self._enforce_wrong:
            self.plus_first_fail_reason = "wrong_direction"
            self.plus_first_fail_ms = fr.elapsed_ms

    def mark_passed(self) -> None:
        """Record when the live Challenge1Session reported the step held (PASSED_STEP)."""
        if getattr(self, "passed_ms", None) is None:
            self.passed_ms = max(0.0, (self._clock() - self._t0) * 1000.0)

    def finalize_with_session(self, *, gesture_ok: bool, fail_reason: str) -> C1DualVerdict:
        """12-11 review: derive both verdicts from the LIVE session gesture result.

        The live session (shadow: wrong-direction disabled, 18 s) is the single source for
        reached+held. B2 = held within 10 s and no same-face change; S2+ turn-level =
        held and no wrong-direction seen first. Shared aborts deny both.
        """
        out = C1DualVerdict()
        b2_face = plus_face = None
        if self._same_face:
            b2_face, plus_face = _apply_same_face(
                self._frames, expected_identity=self._expected,
                matrices=self._matrices, enabled=True)
        passed_ms = getattr(self, "passed_ms", None)
        if not gesture_ok:
            reason = f"challenge1_failed:{(fail_reason or 'unknown').lower()}"
            out.verdict_b2_reason = out.verdict_plus_reason = reason
            # 12-13: shadow no longer aborts on same-face change; when it fired, it
            # fired before the gesture failed, so it stays the deny reason (as live).
            if b2_face or plus_face:
                if b2_face:
                    out.verdict_b2_reason = f"challenge1_failed:{b2_face}"
                if plus_face:
                    out.verdict_plus_reason = f"challenge1_failed:{plus_face}"
                    out.plus_first_fail_reason = plus_face
                    out.plus_first_fail_ms = _first_same_face_fail_ms(
                        self._frames, self._expected, self._matrices)
                return out
            # 12-12: S2+ rule (e.g. wrong_direction) fired before the live session failed
            # (shadow keeps the session running) -> it is the S2+ deny reason; verdicts unchanged.
            if self.plus_first_fail_reason:
                out.verdict_plus_reason = f"challenge1_failed:{self.plus_first_fail_reason}"
                out.plus_first_fail_reason = self.plus_first_fail_reason
                out.plus_first_fail_ms = self.plus_first_fail_ms
        else:
            if b2_face:
                out.verdict_b2_reason = f"challenge1_failed:{b2_face}"
            elif passed_ms is not None and passed_ms > B2_STEP_TIMEOUT_MS:
                out.verdict_b2_reason = "challenge1_failed:timeout"
            else:
                out.verdict_b2, out.verdict_b2_reason = VERDICT_ACCEPT, "challenge1_b2_ok"
            face_ms = (_first_same_face_fail_ms(self._frames, self._expected, self._matrices)
                       if plus_face else None)
            tracker_first = (self.plus_first_fail_reason and (
                face_ms is None or (self.plus_first_fail_ms is not None
                                    and self.plus_first_fail_ms < face_ms)))
            if plus_face and not tracker_first:
                out.verdict_plus_reason = f"challenge1_failed:{plus_face}"
                out.plus_first_fail_reason = plus_face
                out.plus_first_fail_ms = face_ms
            elif self.plus_first_fail_reason:
                out.verdict_plus_reason = f"challenge1_failed:{self.plus_first_fail_reason}"
                out.plus_first_fail_reason = self.plus_first_fail_reason
                out.plus_first_fail_ms = self.plus_first_fail_ms
            else:
                out.verdict_plus, out.verdict_plus_reason = VERDICT_ACCEPT, "challenge1_plus_ok"
        return out

    def finalize(self) -> C1DualVerdict:
        v = verdict_from_step_frames(
            self._frames,
            expected_identity=self._expected,
            matrices=self._matrices,
            same_face_enabled=self._same_face,
            hold_ms=self._hold_ms,
        )
        if self.plus_first_fail_reason and not v.plus_first_fail_reason:
            v.plus_first_fail_reason = self.plus_first_fail_reason
            v.plus_first_fail_ms = self.plus_first_fail_ms
        return v


def shadow_allows_continue_after_plus_fail(plus_only_reason: str) -> bool:
    return plus_only_reason in ("wrong_direction", "timeout", "static_no_move")


def format_dual_verdict_console(verdict: C1DualVerdict) -> str:
    return (
        f"verdict_b2={verdict.verdict_b2} ({verdict.verdict_b2_reason}) "
        f"verdict_plus={verdict.verdict_plus} ({verdict.verdict_plus_reason})"
    )


# --- S3 voice (B3 vs S3+) ----------------------------------------------------

@dataclass
class C2RuleSetRunConfig:
    """Optional S3 B3/S3+ dual verdict wiring (random_voice / voice_only)."""

    rules: str = "plus"
    shadow: bool = False
    disabled_rules: frozenset[str] = frozenset()


RTCAPTCHA_SPEECH_ONSET_MAX_S = 5.0
REASON_LATE_RESPONSE_ONSET = "late_response_onset"
REASON_B3_TRANSCRIPT_MISMATCH = "b3_transcript_mismatch"
REASON_PLUS_TRANSCRIPT_MISMATCH = "wrong_words"

C2_SHARED_CAPTURE_ABORT = frozenset(
    {
        "multiple_faces",
        "identity_mismatch",
        "face_evidence_unavailable",
        "cancelled",
        "capture_error",
        "audio_error",
    }
)


@dataclass
class C2DualVerdict:
    verdict_b3: str = VERDICT_DENY
    verdict_b3_reason: str = ""
    verdict_plus: str = VERDICT_DENY
    verdict_plus_reason: str = ""
    plus_first_fail_reason: str = ""
    plus_first_fail_ms: float | None = None


@dataclass
class C2EvidenceSnapshot:
    """Pure inputs for B3/S3+ dual verdict helpers (tests + post-capture replay)."""

    capture_fail_reason: str = ""
    issued_t: float = 0.0
    response_open_t: float = 0.0
    response_start_t: float | None = None
    response_end_t: float | None = None
    speech_ms: int = 0
    ended_by_silence: bool = False
    has_audio: bool = False
    audio_ok: bool = True
    response_before_challenge: bool = False
    word_errors: int | None = None
    speaker_ok: bool = False
    lipsync_ok: bool = False
    pad_spoof_veto: bool = False
    face_frames: int = 0
    min_face_frames: int = 5
    per_frame_face_fail: str = ""
    face_coverage_ok: bool = True
    max_face_gap_s: float | None = None
    plus_first_fail_reason: str = ""


def speech_onset_late(snap: C2EvidenceSnapshot) -> bool:
    if snap.response_start_t is None or snap.response_open_t <= 0:
        return False
    return (snap.response_start_t - snap.response_open_t) > RTCAPTCHA_SPEECH_ONSET_MAX_S


def _c2_shared_fail(snap: C2EvidenceSnapshot) -> str | None:
    reason = (snap.capture_fail_reason or "").strip()
    if reason in C2_SHARED_CAPTURE_ABORT:
        return reason
    if reason == "face_lost" and snap.per_frame_face_fail in ("multiple_faces", "face_lost"):
        return "face_lost"
    if snap.per_frame_face_fail in ("multiple_faces", "face_lost"):
        return snap.per_frame_face_fail
    if not snap.has_audio or snap.response_start_t is None or snap.speech_ms == 0:
        return "no_speech"
    if speech_onset_late(snap):
        return REASON_LATE_RESPONSE_ONSET
    if not snap.ended_by_silence:
        return "timeout"
    if not snap.audio_ok:
        return "audio_error"
    if snap.face_frames < snap.min_face_frames:
        return "face_lost"
    if not snap.speaker_ok:
        return "wrong_speaker"
    if not snap.lipsync_ok:
        return "no_lip_sync"
    return None


def plus_only_fail_from_snapshot(snap: C2EvidenceSnapshot) -> str | None:
    if snap.plus_first_fail_reason:
        return snap.plus_first_fail_reason
    if snap.response_before_challenge:
        return "response_before_challenge"
    if snap.max_face_gap_s is not None and snap.max_face_gap_s > 1.0:
        return "face_lost"
    if not snap.face_coverage_ok:
        return "face_lost"
    if snap.ended_by_silence and 0 < snap.speech_ms < 1500:
        return "no_speech"
    if snap.pad_spoof_veto:
        return "pad_spoof"
    return None


def verdict_b3_from_snapshot(snap: C2EvidenceSnapshot) -> tuple[str, str]:
    """B3 (rtCaptcha exact words + Firc passive PAD during C2, T009)."""
    shared = _c2_shared_fail(snap)
    if shared:
        return VERDICT_DENY, shared
    if snap.pad_spoof_veto:
        return VERDICT_DENY, "pad_spoof"
    if snap.word_errors is None:
        return VERDICT_DENY, "analysis_error"
    if snap.word_errors > 0:
        return VERDICT_DENY, REASON_B3_TRANSCRIPT_MISMATCH
    return VERDICT_ACCEPT, "c2_b3_ok"


def verdict_plus_from_snapshot(snap: C2EvidenceSnapshot) -> tuple[str, str]:
    plus_only = plus_only_fail_from_snapshot(snap)
    if plus_only:
        return VERDICT_DENY, plus_only
    shared = _c2_shared_fail(snap)
    if shared:
        return VERDICT_DENY, shared
    if snap.word_errors is None:
        return VERDICT_DENY, "analysis_error"
    if snap.word_errors > 2:
        return VERDICT_DENY, REASON_PLUS_TRANSCRIPT_MISMATCH
    return VERDICT_ACCEPT, "c2_plus_ok"


def dual_verdict_from_snapshot(snap: C2EvidenceSnapshot) -> C2DualVerdict:
    out = C2DualVerdict()
    out.verdict_b3, out.verdict_b3_reason = verdict_b3_from_snapshot(snap)
    out.verdict_plus, out.verdict_plus_reason = verdict_plus_from_snapshot(snap)
    out.plus_first_fail_reason = snap.plus_first_fail_reason or (
        plus_only_fail_from_snapshot(snap) or ""
    )
    return out


def _capture_has_audio(audio: Any) -> bool:
    if audio is None:
        return False
    try:
        return len(audio) > 0
    except TypeError:
        return False


def snapshot_from_c2(
    capture: Any,
    result: Any,
    *,
    expected_user: str = "",
    min_face_frames: int = 5,
) -> C2EvidenceSnapshot:
    """Build a snapshot from live ``VoiceCapture`` + ``C2Result`` after analysis."""
    import numpy as np

    faces = list(getattr(capture, "faces", None) or [])
    face_times = np.array([float(f.t) for f in faces], dtype=np.float64) if faces else np.empty(0)
    max_gap = float(np.max(np.diff(face_times))) if face_times.size > 1 else None
    coverage_ok = True
    rsp_start = getattr(capture, "response_start_t", None)
    rsp_end = getattr(capture, "response_end_t", None)
    max_frame_gap = 1.0
    if rsp_start is not None and rsp_end is not None and face_times.size:
        if (
            np.any(np.diff(face_times) <= 0)
            or np.any(np.diff(face_times) > max_frame_gap)
            or face_times[0] > rsp_start + max_frame_gap
            or face_times[-1] < rsp_end - max_frame_gap
        ):
            coverage_ok = False
    response_before = False
    if rsp_start is not None:
        issued_t = float(getattr(capture, "issued_t", 0.0) or 0.0)
        response_open_t = float(getattr(capture, "response_open_t", 0.0) or 0.0)
        response_before = rsp_start < max(issued_t, response_open_t)
    per_fail = str(getattr(capture, "per_frame_face_fail", "") or "")
    if not per_fail and expected_user and faces:
        from c2_voice import face_failure

        for face in faces:
            fr = face_failure(face, expected_user)
            if fr:
                per_fail = fr
                break
    fail_reason = str(getattr(result, "fail_reason", "") or "")
    return C2EvidenceSnapshot(
        capture_fail_reason=str(getattr(capture, "fail_reason", "") or ""),
        issued_t=float(getattr(capture, "issued_t", 0.0) or 0.0),
        response_open_t=float(getattr(capture, "response_open_t", 0.0) or 0.0),
        response_start_t=rsp_start,
        response_end_t=rsp_end,
        speech_ms=int(getattr(capture, "speech_ms", 0) or 0),
        ended_by_silence=bool(getattr(capture, "ended_by_silence", False)),
        has_audio=_capture_has_audio(getattr(capture, "audio", None)),
        audio_ok=fail_reason != "audio_error",
        response_before_challenge=response_before,
        word_errors=getattr(result, "word_errors", None),
        speaker_ok=bool(getattr(result, "speaker_ok", False)),
        lipsync_ok=bool(getattr(result, "lipsync_ok", False)),
        pad_spoof_veto=fail_reason == "pad_spoof",
        face_frames=len(faces),
        min_face_frames=min_face_frames,
        per_frame_face_fail=per_fail,
        face_coverage_ok=coverage_ok,
        max_face_gap_s=max_gap,
        plus_first_fail_reason=str(getattr(capture, "plus_first_fail_reason", "") or ""),
    )


def format_c2_dual_verdict_console(verdict: C2DualVerdict) -> str:
    return (
        f"verdict_b3={verdict.verdict_b3} ({verdict.verdict_b3_reason}) "
        f"verdict_plus={verdict.verdict_plus} ({verdict.verdict_plus_reason})"
    )


def shadow_allows_continue_after_plus_c2_fail(plus_only_reason: str) -> bool:
    return plus_only_reason in (
        "response_before_challenge",
        "face_lost",
        "no_speech",
    )


def capture_fail_is_plus_only(
    reason: str,
    *,
    from_face_gap: bool = False,
) -> bool:
    if from_face_gap:
        return True
    # T009 pad_spoof is enforced for B3/S3+; not a plus-only capture abort.
    return reason == "response_before_challenge"