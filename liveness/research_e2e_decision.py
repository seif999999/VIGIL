"""Research E2E joint auth routing (LOCAL TEST only).

NON-NEGOTIABLE thesis rule:
  Challenge 1 triggers ONLY when the combined assessment is UNCERTAIN —
  never when FasNet is confidently REAL and FaceNet is a confident MATCH.

PAD (FasNet): frozen 5s median REAL-class mass @ 0.95 / SPOOF @ 0.85 / min_valid=5
  → REAL | SPOOF | UNCERTAIN | INVALID | ERROR

Identity (FaceNet): existing binary MATCH_THRESHOLD 9.0 only (UNVALIDATED)
  → MATCH (distance < 9.0) | UNKNOWN (distance >= 9.0) | UNAVAILABLE
  Per-frame gallery match remains min L2 to enrolled embeddings.
  Window aggregation default = min-over-time; optional research
  ``median`` policy compares median(L2) to 9.0 instead.
  There is NO calibrated identity UNCERTAIN zone yet. Do not invent
  gray-zone thresholds. Do not label UNKNOWN as UNCERTAIN.

Supported joint policy:
  REAL + MATCH           → ACCEPT (direct; no Challenge 1)
  UNCERTAIN + MATCH      → Challenge 1
  SPOOF                  → DENY
  UNKNOWN identity       → DENY (confident rejection under binary threshold)
  UNAVAILABLE identity   → DENY / fail closed
  INVALID/ERROR PAD      → RETRY then fail closed

Not yet implementable (no identity UNCERTAIN state):
  REAL + identity UNCERTAIN → Challenge 1
  both UNCERTAIN           → Challenge 1

Post-Challenge 1: gesture never ACCEPT; require fresh PAD REAL + MATCH.
If still UNCERTAIN after C1 → Challenge 2 unavailable (fail closed).
Face-stage ACCEPT here is research-only while Challenge 2 is unimplemented.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

from facenet_identity import MATCH_THRESHOLD, MATCH_THRESHOLD_STATUS
from research_e2e_pad import (
    FROZEN_PAD_MIN_VALID,
    FROZEN_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    FROZEN_PAD_WINDOW_S,
)


class E2EPhase(str, enum.Enum):
    COLLECTING_PAD = "COLLECTING_PAD"
    AWAITING_CHALLENGE1 = "AWAITING_CHALLENGE1"
    CHALLENGE1_RUNNING = "CHALLENGE1_RUNNING"
    # After LOOK_LEFT/RIGHT: wait for frontal pose before fresh PAD/FaceNet.
    RECENTERING_POST_C1 = "RECENTERING_POST_C1"
    # Initial auth: identity UNAVAILABLE solely due to unsupported pose (e.g.
    # extreme_yaw_for_embed) — FACE CAMERA then fresh PAD window (not ACCEPT).
    RECENTERING_UNSUPPORTED_POSE = "RECENTERING_UNSUPPORTED_POSE"
    COLLECTING_POST_C1_PAD = "COLLECTING_POST_C1_PAD"
    CHALLENGE2_BLOCKED = "CHALLENGE2_BLOCKED"
    ACCEPT = "ACCEPT"
    DENY = "DENY"
    RETRY = "RETRY"


# Max FACE-CAMERA pose reacquires per attempt before fail-closed DENY.
DEFAULT_MAX_POSE_RECENTERS = 2


def is_unsupported_pose_identity_gap(
    *,
    n_facenet_ok: int,
    unsupported_pose_count: int,
    other_invalid_count: int = 0,
) -> bool:
    """True when the window had no usable FaceNet and pose was the blocker.

    Covers ``extreme_yaw_for_embed`` and ``interocular_too_small`` (collapsed
    SCRFD eye pair on near-profile). PAD may still be REAL — this is not an
    identity comparison failure. Does not loosen FaceNet/PAD thresholds.
    """
    if int(n_facenet_ok) > 0:
        return False
    pose_n = int(unsupported_pose_count)
    if pose_n <= 0:
        return False
    other = int(other_invalid_count)
    total_inv = pose_n + other
    # Require pose-majority (≥70%) so mixed OpenCV/crop failures still DENY.
    return pose_n >= max(3, int(0.7 * total_inv))


class E2EDecision(str, enum.Enum):
    PENDING = "PENDING"
    ACCEPT = "ACCEPT"
    DENY = "DENY"
    RETRY = "RETRY"
    CHALLENGE1_REQUIRED = "CHALLENGE1_REQUIRED"
    CHALLENGE2_UNAVAILABLE = "CHALLENGE2_UNAVAILABLE"


class IdentityState(str, enum.Enum):
    """Binary FaceNet outcome — no calibrated UNCERTAIN."""

    MATCH = "MATCH"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"
    # Placeholder for future evidence-based gray zone (not activated).
    UNCERTAIN_NOT_AVAILABLE = "UNCERTAIN_NOT_AVAILABLE"


STAGE_STATUS = {
    "scrfd": "IMPLEMENTED",
    "fasnet_frozen_pad": "IMPLEMENTED",
    "facenet_binary_match": "IMPLEMENTED",
    "facenet_uncertain_zone": "NOT_AVAILABLE_NO_CALIBRATION",
    "challenge1_on_joint_uncertain": "IMPLEMENTED",
    "challenge1_on_real_match": "DISABLED_BY_THESIS",
    "challenge2_voice": "NOT_IMPLEMENTED",
    "default_live_auth": "UNCHANGED",
}

KNOWN_LIMITATION = (
    "Moving printed photographs can sometimes fool FasNet and may also fool "
    "landmark-based head-motion checks. Integration does not eliminate this."
)

FACENET_UNCERTAIN_GAP = (
    "FaceNet exposes only MATCH_THRESHOLD=9.0 (UNVALIDATED_FRIEND_THRESHOLD). "
    "GENUINE/IMPOSTOR distance logs may exist under data/identity_calibration/, "
    "but a defensible MATCH/UNCERTAIN/UNKNOWN gray zone is still not activated "
    "(more impostors needed). UNKNOWN (distance >= 9.0) is a confident "
    "rejection under the binary rule — not identity UNCERTAIN. Joint cases "
    "that require identity UNCERTAIN remain unimplemented."
)

# Default = historical min-over-time. ``median`` is opt-in research only.
IDENTITY_AGG_MIN = "min"
IDENTITY_AGG_MEDIAN = "median"
IDENTITY_AGG_POLICIES = (IDENTITY_AGG_MIN, IDENTITY_AGG_MEDIAN)


@dataclass(frozen=True)
class IdentityWindowSummary:
    """Identity over a PAD window — separate from PAD state.

    Per-frame scores remain nearest-gallery L2. Window MATCH uses
    ``agg_policy``: ``min`` (default) or experimental ``median``.
    Diagnostics always expose min/median/max and n_below.
    """

    n_facenet_ok: int
    best_distance: float | None
    median_distance: float | None
    max_distance: float | None
    n_below_threshold: int
    recognized: bool
    best_identity: str | None
    state: IdentityState
    threshold: float = MATCH_THRESHOLD
    threshold_status: str = MATCH_THRESHOLD_STATUS
    # True when min would MATCH but median would not — intermittent collision.
    min_median_disagreement: bool = False
    # Distance that drove MATCH/UNKNOWN under the active aggregation policy.
    decision_distance: float | None = None
    agg_policy: str = IDENTITY_AGG_MIN

    @property
    def unknown(self) -> bool:
        return self.state == IdentityState.UNKNOWN


@dataclass(frozen=True)
class E2ERoute:
    decision: E2EDecision
    phase: E2EPhase
    reason: str
    pad_state: str
    identity_state: str
    identity_recognized: bool
    next_action: str
    joint_summary: str


def normalize_identity_agg_policy(policy: str | None) -> str:
    p = (policy or IDENTITY_AGG_MIN).strip().lower()
    if p not in IDENTITY_AGG_POLICIES:
        raise ValueError(
            f"Unknown FaceNet window aggregation policy {policy!r}; "
            f"expected one of {IDENTITY_AGG_POLICIES}"
        )
    return p


def summarize_identity(
    distances: list[tuple[float, str | None]],
    *,
    threshold: float = MATCH_THRESHOLD,
    agg_policy: str = IDENTITY_AGG_MIN,
) -> IdentityWindowSummary:
    """Aggregate FaceNet L2s for a PAD window.

    Default ``agg_policy='min'``: MATCH iff min(L2) < threshold (legacy).
    Experimental ``agg_policy='median'``: MATCH iff median(L2) < threshold.
    Threshold stays MATCH_THRESHOLD (9.0, UNVALIDATED). Per-frame gallery
    nearest-neighbor matching is unchanged; only the window reduce changes.
    """
    import statistics

    policy = normalize_identity_agg_policy(agg_policy)

    if not distances:
        return IdentityWindowSummary(
            n_facenet_ok=0,
            best_distance=None,
            median_distance=None,
            max_distance=None,
            n_below_threshold=0,
            recognized=False,
            best_identity=None,
            state=IdentityState.UNAVAILABLE,
            threshold=threshold,
            decision_distance=None,
            agg_policy=policy,
        )
    vals = [float(d) for d, _ in distances]
    best_d, best_id_min = min(distances, key=lambda t: t[0])
    best_d_f = float(best_d)
    med = float(statistics.median(vals))
    mx = float(max(vals))
    n_below = sum(1 for v in vals if v < threshold)
    # Identity label for median policy: sample closest to the median L2.
    med_id = min(distances, key=lambda t: abs(float(t[0]) - med))[1]

    if policy == IDENTITY_AGG_MEDIAN:
        decision_d = med
        decision_id = med_id
    else:
        decision_d = best_d_f
        decision_id = best_id_min

    matched = bool(decision_d < threshold)
    min_would_match = bool(best_d_f < threshold)
    disagree = bool(min_would_match and med >= threshold)
    return IdentityWindowSummary(
        n_facenet_ok=len(distances),
        best_distance=best_d_f,
        median_distance=med,
        max_distance=mx,
        n_below_threshold=n_below,
        recognized=matched,
        best_identity=decision_id,
        state=IdentityState.MATCH if matched else IdentityState.UNKNOWN,
        threshold=threshold,
        min_median_disagreement=disagree,
        decision_distance=decision_d,
        agg_policy=policy,
    )


def compare_agg_decisions(
    distances: list[tuple[float, str | None]],
    *,
    threshold: float = MATCH_THRESHOLD,
) -> dict[str, Any]:
    """Side-by-side min vs median window decisions (research diagnostics)."""
    min_s = summarize_identity(distances, threshold=threshold, agg_policy=IDENTITY_AGG_MIN)
    med_s = summarize_identity(
        distances, threshold=threshold, agg_policy=IDENTITY_AGG_MEDIAN
    )
    return {
        "threshold": threshold,
        "threshold_status": MATCH_THRESHOLD_STATUS,
        "n": len(distances),
        "min": {
            "state": min_s.state.value,
            "decision_distance": min_s.decision_distance,
            "recognized": min_s.recognized,
        },
        "median": {
            "state": med_s.state.value,
            "decision_distance": med_s.decision_distance,
            "recognized": med_s.recognized,
        },
        "min_median_disagreement": min_s.min_median_disagreement,
        "decisions_differ": min_s.state != med_s.state,
    }


def joint_label(pad_state: str, identity: IdentityWindowSummary) -> str:
    return f"PAD={pad_state}/{identity.state.value}"


def route_after_pad_window(
    *,
    pad_state: str,
    identity: IdentityWindowSummary,
    post_challenge1: bool = False,
    max_invalid_retries: int = 3,
    invalid_retry_count: int = 0,
    unsupported_pose: bool = False,
    pose_recenter_count: int = 0,
    max_pose_recenters: int = DEFAULT_MAX_POSE_RECENTERS,
) -> E2ERoute:
    """Map frozen PAD + binary identity to the next integrated action."""
    st = (pad_state or "").upper()
    id_st = identity.state
    jl = joint_label(st, identity)

    def _route(
        decision: E2EDecision,
        phase: E2EPhase,
        reason: str,
        next_action: str,
    ) -> E2ERoute:
        return E2ERoute(
            decision=decision,
            phase=phase,
            reason=reason,
            pad_state=st,
            identity_state=id_st.value,
            identity_recognized=identity.recognized,
            next_action=next_action,
            joint_summary=jl,
        )

    if st == "SPOOF":
        return _route(
            E2EDecision.DENY,
            E2EPhase.DENY,
            "pad_spoof",
            "fail_closed_spoof",
        )

    if st in ("INVALID", "ERROR"):
        if invalid_retry_count + 1 >= max_invalid_retries:
            return _route(
                E2EDecision.DENY,
                E2EPhase.DENY,
                f"pad_{st.lower()}_retries_exhausted",
                "fail_closed_insufficient_evidence",
            )
        return _route(
            E2EDecision.RETRY,
            E2EPhase.RETRY,
            f"pad_{st.lower()}_retry",
            "collect_another_pad_window",
        )

    if id_st == IdentityState.UNAVAILABLE:
        # Pose-unsupported gap: offer bounded FACE CAMERA then fresh window.
        # Never ACCEPT here — evidence must be recollected after recenter.
        if (
            unsupported_pose
            and st in ("REAL", "UNCERTAIN")
            and int(pose_recenter_count) < int(max_pose_recenters)
        ):
            return _route(
                E2EDecision.PENDING,
                E2EPhase.RECENTERING_UNSUPPORTED_POSE,
                "identity_unavailable_unsupported_pose_recenter",
                "recenter_face_camera_then_fresh_pad",
            )
        if unsupported_pose and int(pose_recenter_count) >= int(max_pose_recenters):
            return _route(
                E2EDecision.DENY,
                E2EPhase.DENY,
                "identity_unavailable_pose_recenter_exhausted",
                "fail_closed_pose_recenter_exhausted",
            )
        return _route(
            E2EDecision.DENY,
            E2EPhase.DENY,
            "identity_unavailable",
            "fail_closed_no_facenet",
        )

    # Binary FaceNet: distance >= 9.0 is confident UNKNOWN — not UNCERTAIN.
    if id_st == IdentityState.UNKNOWN:
        return _route(
            E2EDecision.DENY,
            E2EPhase.DENY,
            "unknown_identity",
            "fail_closed_unknown_identity",
        )

    # From here: identity is MATCH
    if st == "UNCERTAIN":
        if post_challenge1:
            return _route(
                E2EDecision.CHALLENGE2_UNAVAILABLE,
                E2EPhase.CHALLENGE2_BLOCKED,
                "challenge_2_not_implemented_after_c1_still_uncertain",
                "fail_closed_challenge2_unavailable",
            )
        return _route(
            E2EDecision.CHALLENGE1_REQUIRED,
            E2EPhase.AWAITING_CHALLENGE1,
            "joint_uncertain_pad_uncertain_identity_match",
            "run_challenge1",
        )

    if st == "REAL":
        if post_challenge1:
            return _route(
                E2EDecision.ACCEPT,
                E2EPhase.ACCEPT,
                "post_c1_pad_real_and_match",
                "accept_face_stage_research_only",
            )
        # Thesis: confident REAL + MATCH → ACCEPT directly (no Challenge 1).
        return _route(
            E2EDecision.ACCEPT,
            E2EPhase.ACCEPT,
            "joint_confident_real_and_match",
            "accept_direct",
        )

    return _route(
        E2EDecision.DENY,
        E2EPhase.DENY,
        f"pad_unhandled_state:{st}",
        "fail_closed",
    )


REASON_PASSIVE_PAD_UNCERTAIN = "passive_pad_uncertain"
REASON_PASSIVE_NO_FACE = "no_face"


def apply_passive_mode_route(route: E2ERoute) -> E2ERoute:
    """Binary passive auth: only REAL+MATCH ACCEPT; everything else DENY.

    Wrapper outside ``route_after_pad_window`` — challenge routing stays frozen.
    No Challenge 1, recenter, or PAD-window retries in passive mode.
    """
    if route.decision == E2EDecision.ACCEPT:
        return route
    if route.decision == E2EDecision.DENY:
        return route

    def _to_deny(reason: str, next_action: str = "fail_closed_passive") -> E2ERoute:
        return E2ERoute(
            decision=E2EDecision.DENY,
            phase=E2EPhase.DENY,
            reason=reason,
            pad_state=route.pad_state,
            identity_state=route.identity_state,
            identity_recognized=route.identity_recognized,
            next_action=next_action,
            joint_summary=route.joint_summary,
        )

    if route.decision == E2EDecision.CHALLENGE1_REQUIRED:
        return _to_deny(REASON_PASSIVE_PAD_UNCERTAIN)
    if route.decision == E2EDecision.CHALLENGE2_UNAVAILABLE:
        return _to_deny(route.reason or "passive_challenge2_blocked")
    if route.decision == E2EDecision.RETRY:
        st = (route.pad_state or "").upper()
        if st in ("INVALID", "ERROR"):
            return _to_deny(REASON_PASSIVE_NO_FACE, "fail_closed_no_face")
        return _to_deny(route.reason or "passive_retry_denied")
    if route.decision == E2EDecision.PENDING:
        if route.phase == E2EPhase.RECENTERING_UNSUPPORTED_POSE:
            return _to_deny("identity_unavailable", "fail_closed_no_facenet")
        return _to_deny(route.reason or "passive_pending_denied")
    return _to_deny(route.reason or "passive_deny")


REASON_IDENTITY_CHANGED_AFTER_C1 = "identity_changed_after_c1"


def enforce_same_identity_after_c1(
    route: E2ERoute,
    *,
    identity: IdentityWindowSummary,
    expected_identity: str | None,
    post_challenge1: bool,
) -> E2ERoute:
    """Post-C1 ACCEPT requires the same enrolled person as before the challenge.

    Wrapper OUTSIDE ``route_after_pad_window`` (frozen routing untouched): an
    ACCEPT on the post-C1 window is downgraded to DENY when the window's
    best_identity differs from the identity that triggered Challenge 1. A
    missing expected identity fails closed. No threshold is involved.
    """
    if not post_challenge1 or route.decision != E2EDecision.ACCEPT:
        return route
    if expected_identity and identity.best_identity == expected_identity:
        return route
    return E2ERoute(
        decision=E2EDecision.DENY,
        phase=E2EPhase.DENY,
        reason=REASON_IDENTITY_CHANGED_AFTER_C1,
        pad_state=route.pad_state,
        identity_state=route.identity_state,
        identity_recognized=route.identity_recognized,
        next_action="fail_closed_identity_changed_after_c1",
        joint_summary=route.joint_summary,
    )


def route_after_challenge1(
    *,
    succeeded_gesture: bool,
    fail_reason: str | None,
) -> E2ERoute:
    """Gesture alone never ACCEPT — first recenter, then fresh PAD collection.

    Immediate COLLECTING_POST_C1_PAD after LOOK_LEFT/RIGHT leaves the subject
    yawed; SCRFD profile crops then fail DeepFace OpenCV extract (conf<=0).
    Research sequencing: RECENTERING_POST_C1 → COLLECTING_POST_C1_PAD.
    """
    if not succeeded_gesture:
        return E2ERoute(
            decision=E2EDecision.DENY,
            phase=E2EPhase.DENY,
            reason=f"challenge1_failed:{fail_reason or 'unknown'}",
            pad_state="N/A",
            identity_state="N/A",
            identity_recognized=False,
            next_action="fail_closed_challenge1",
            joint_summary="C1=FAIL",
        )
    return E2ERoute(
        decision=E2EDecision.PENDING,
        phase=E2EPhase.RECENTERING_POST_C1,
        reason="challenge1_gesture_ok_recenter_then_pad",
        pad_state="N/A",
        identity_state="N/A",
        identity_recognized=True,
        next_action="recenter_post_c1_then_collect_pad",
        joint_summary="C1=GESTURE_OK",
    )


def frozen_pad_banner(*, identity_agg_policy: str = IDENTITY_AGG_MIN) -> dict[str, Any]:
    policy = normalize_identity_agg_policy(identity_agg_policy)
    return {
        "window_s": FROZEN_PAD_WINDOW_S,
        "method": "median_real",
        "real_min": FROZEN_PAD_REAL_MIN,
        "spoof_min": FROZEN_PAD_SPOOF_MIN,
        "min_valid": FROZEN_PAD_MIN_VALID,
        "match_threshold": MATCH_THRESHOLD,
        "match_threshold_status": MATCH_THRESHOLD_STATUS,
        "identity_window_agg": policy,
        "identity_window_agg_note": (
            "min = legacy min-L2 over PAD window; "
            "median = experimental median-L2 (opt-in research)"
        ),
        "stages": dict(STAGE_STATUS),
        "known_limitation": KNOWN_LIMITATION,
        "facenet_uncertain_gap": FACENET_UNCERTAIN_GAP,
        "production_activation": False,
        "challenge1_policy": "only_on_joint_uncertainty_pad_uncertain_plus_match",
    }
