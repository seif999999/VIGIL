"""Research E2E joint auth routing (LOCAL TEST only).

S2/S3 require Challenge 1 before an otherwise acceptable decision.
The base joint route is shared with passive, fixed, and legacy modes.

PAD (FasNet): frozen 5s median REAL-class mass, auth REAL >= 0.99 (all modes;
  enrollment per-frame check stays 0.95) / SPOOF @ 0.85 / min_valid=5
  -> REAL | SPOOF | UNCERTAIN | INVALID | ERROR

Identity (FaceNet), window decision distance d (active agg policy):
  d < 7.0        -> MATCH      (confident; OPERATING_POINT_NOT_CALIBRATED)
  7.0 <= d < 9.0 -> UNCERTAIN  (operating point chosen, NOT calibrated)
  d >= 9.0       -> UNKNOWN    (MATCH_THRESHOLD 9.0 unchanged)
  no usable FaceNet -> UNAVAILABLE
  Per-frame gallery match remains min L2 to enrolled embeddings.
  Window aggregation default = min-over-time; the live run uses ``median``.

Joint policy, before Challenge 1:
  REAL + MATCH           -> ACCEPT (direct; no Challenge 1)
  REAL + UNCERTAIN       -> Challenge 1
  UNCERTAIN + MATCH      -> Challenge 1
  UNCERTAIN + UNCERTAIN  -> Challenge 1
  SPOOF                  -> DENY
  UNKNOWN identity       -> DENY (confident rejection)
  UNAVAILABLE identity   -> DENY / fail closed
  INVALID/ERROR PAD      -> RETRY then fail closed

Legacy/fixed post-Challenge 1 (fresh window; gesture passed; not SPOOF; identity not
UNKNOWN/UNAVAILABLE):
  REAL + MATCH           -> ACCEPT
  UNCERTAIN + MATCH      -> ACCEPT (fusion)
  REAL + UNCERTAIN       -> ACCEPT (fusion, identity uncertain)
  UNCERTAIN + UNCERTAIN  -> ACCEPT (fusion, identity uncertain)
  Same-person is enforced afterwards by ``enforce_same_identity_after_c1``.
For random/random_voice, apply_random_cascade_route requires C1 before ACCEPT:
random denies remaining uncertainty; random_voice runs C2. All post-C1 routes
bind the same expected enrolled identity. C2 is research-only and uncalibrated.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, replace
from typing import Any

from facenet_identity import MATCH_THRESHOLD, MATCH_THRESHOLD_STATUS
from research_e2e_pad import (
    FROZEN_PAD_MIN_VALID,
    AUTH_PAD_REAL_MIN,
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
    AWAITING_CHALLENGE2 = "AWAITING_CHALLENGE2"
    CHALLENGE2_RUNNING = "CHALLENGE2_RUNNING"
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
    CHALLENGE2_REQUIRED = "CHALLENGE2_REQUIRED"
    CHALLENGE2_UNAVAILABLE = "CHALLENGE2_UNAVAILABLE"


class IdentityState(str, enum.Enum):
    """FaceNet window outcome. UNCERTAIN = 7.0 <= d < 9.0 (not calibrated)."""

    MATCH = "MATCH"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"
    # Legacy placeholder kept for compatibility (never produced).
    UNCERTAIN_NOT_AVAILABLE = "UNCERTAIN_NOT_AVAILABLE"


STAGE_STATUS = {
    "scrfd": "IMPLEMENTED",
    "fasnet_frozen_pad": "IMPLEMENTED",
    "facenet_binary_match": "IMPLEMENTED",
    "facenet_uncertain_zone": "OPERATING_POINT_7.0_9.0_NOT_CALIBRATED",
    "challenge1_on_joint_uncertain": "IMPLEMENTED",
    "challenge1_on_real_match": "DISABLED_BY_THESIS",
    "challenge2_voice": "IMPLEMENTED_OPERATING_POINT_NOT_CALIBRATED",
    "default_live_auth": "UNCHANGED",
}

KNOWN_LIMITATION = (
    "Moving printed photographs can sometimes fool FasNet and may also fool "
    "landmark-based head-motion checks. Integration does not eliminate this."
)

# Identity gray zone operating point (chosen, not calibrated).
IDENTITY_CONFIDENT_MATCH_L2 = 7.0  # Seif 11-18: 6.0 -> 7.0 (64/83 genuine below 7)
IDENTITY_CONFIDENT_MATCH_STATUS = "OPERATING_POINT_NOT_CALIBRATED"

FACENET_UNCERTAIN_GAP = (
    "FaceNet identity zones are an OPERATING POINT chosen by the owner, NOT "
    "calibrated: decision distance d < 7.0 = MATCH, 7.0 <= d < 9.0 = UNCERTAIN, "
    "d >= 9.0 = UNKNOWN (MATCH_THRESHOLD=9.0, UNVALIDATED_FRIEND_THRESHOLD). "
    "There is no impostor data supporting the 7.0 boundary; the UNCERTAIN "
    "zone only exists so Challenge 1 has work to do."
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
    confident_threshold: float = IDENTITY_CONFIDENT_MATCH_L2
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
    confident_threshold: float = IDENTITY_CONFIDENT_MATCH_L2,
) -> IdentityWindowSummary:
    """Aggregate FaceNet L2s for a PAD window.

    Default ``agg_policy='min'``: MATCH iff min(L2) < threshold (legacy).
    Experimental ``agg_policy='median'``: MATCH iff median(L2) < threshold.
    Zones on the decision distance d: d < confident_threshold (7.0) MATCH;
    confident <= d < threshold (9.0) UNCERTAIN; d >= 9.0 UNKNOWN.
    ``recognized`` stays "d < threshold" (True for MATCH and UNCERTAIN), so
    callers must check ``state`` before treating it as a confident match.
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
    conf = min(float(confident_threshold), float(threshold))
    if decision_d < conf:
        id_state = IdentityState.MATCH
    elif matched:
        id_state = IdentityState.UNCERTAIN
    else:
        id_state = IdentityState.UNKNOWN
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
        state=id_state,
        threshold=threshold,
        confident_threshold=conf,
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
    """Map frozen PAD + identity (MATCH/UNCERTAIN/UNKNOWN) to the next action."""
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

    # distance >= 9.0 is confident UNKNOWN - not UNCERTAIN.
    if id_st == IdentityState.UNKNOWN:
        return _route(
            E2EDecision.DENY,
            E2EPhase.DENY,
            "unknown_identity",
            "fail_closed_unknown_identity",
        )

    # From here: identity is MATCH or UNCERTAIN (7.0 <= d < 9.0).
    id_uncertain = id_st == IdentityState.UNCERTAIN

    if st == "UNCERTAIN":
        if post_challenge1:
            # Fusion: the pre-C1 window was uncertain (that triggered C1), the
            # gesture passed, and the post-C1 window is not SPOOF and identity
            # is not UNKNOWN. Same-person is enforced afterwards by
            # ``enforce_same_identity_after_c1``. No score floor (to be decided
            # from attack data).
            return _route(
                E2EDecision.ACCEPT,
                E2EPhase.ACCEPT,
                REASON_POST_C1_FUSION_ACCEPT_ID_UNCERTAIN
                if id_uncertain
                else REASON_POST_C1_FUSION_ACCEPT,
                "accept_face_stage_research_only",
            )
        return _route(
            E2EDecision.CHALLENGE1_REQUIRED,
            E2EPhase.AWAITING_CHALLENGE1,
            "joint_uncertain_pad_uncertain_identity_uncertain"
            if id_uncertain
            else "joint_uncertain_pad_uncertain_identity_match",
            "run_challenge1",
        )

    if st == "REAL":
        if post_challenge1:
            return _route(
                E2EDecision.ACCEPT,
                E2EPhase.ACCEPT,
                REASON_POST_C1_REAL_ID_UNCERTAIN
                if id_uncertain
                else "post_c1_pad_real_and_match",
                "accept_face_stage_research_only",
            )
        if id_uncertain:
            return _route(
                E2EDecision.CHALLENGE1_REQUIRED,
                E2EPhase.AWAITING_CHALLENGE1,
                "joint_uncertain_pad_real_identity_uncertain",
                "run_challenge1",
            )
        # Thesis: confident REAL + MATCH -> ACCEPT directly (no Challenge 1).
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


REASON_POST_C1_FUSION_ACCEPT = "post_c1_fusion_gesture_ok_not_spoof_match"
REASON_POST_C1_REAL_ID_UNCERTAIN = "post_c1_fusion_gesture_ok_real_identity_uncertain"
REASON_POST_C1_FUSION_ACCEPT_ID_UNCERTAIN = (
    "post_c1_fusion_gesture_ok_not_spoof_identity_uncertain"
)
REASON_PASSIVE_PAD_UNCERTAIN = "passive_pad_uncertain"
REASON_PASSIVE_IDENTITY_UNCERTAIN = "passive_identity_uncertain"
REASON_PASSIVE_JOINT_UNCERTAIN = "passive_joint_uncertain"
REASON_PASSIVE_NO_FACE = "no_face"


REASON_CASCADE_C1_REQUIRED = "cascade_c1_required_passive_cannot_accept"
REASON_PRE_C1_HARD_DENY_C1 = "pre_c1_hard_deny_c1_required"
REASON_VOICE_ONLY_REQUIRED = "voice_only_required_after_passive"
REASON_PRE_C2_HARD_DENY_C2 = "pre_c2_hard_deny_c2_required"

# Pre-C1 terminal denies that still run C1 in S2 ``random`` (face seen; not no_face).
PRE_C1_HARD_DENY_REASONS: frozenset[str] = frozenset(
    {"pad_spoof", "unknown_identity", "identity_unavailable"}
)


def apply_voice_only_route(route: E2ERoute, *, identity: IdentityWindowSummary) -> E2ERoute:
    """Require voice on every surviving passive route, bound to its face candidate.

    Like S2, a pre-voice hard deny (face seen) still runs C2 so the recording holds
    voice evidence; the live caller keeps the final decision DENY (see
    ``pre_c1_hard_deny_reason``)."""
    if route.decision == E2EDecision.DENY and route.reason in PRE_C1_HARD_DENY_REASONS:
        if not identity.best_identity:
            return route
        return replace(route, decision=E2EDecision.CHALLENGE2_REQUIRED,
                       phase=E2EPhase.AWAITING_CHALLENGE2, reason=REASON_PRE_C2_HARD_DENY_C2,
                       next_action="run_challenge2_voice")
    if route.decision not in (E2EDecision.ACCEPT, E2EDecision.CHALLENGE1_REQUIRED):
        return route
    if not identity.best_identity:
        return replace(route, decision=E2EDecision.DENY, phase=E2EPhase.DENY,
                       reason="voice_only_missing_identity", identity_recognized=False,
                       next_action="fail_closed_unknown_identity")
    return replace(route, decision=E2EDecision.CHALLENGE2_REQUIRED,
                   phase=E2EPhase.AWAITING_CHALLENGE2, reason=REASON_VOICE_ONLY_REQUIRED,
                   next_action="run_challenge2_voice")


def apply_random_cascade_route(route: E2ERoute, *, mode: str,
                               identity: IdentityWindowSummary,
                               expected_identity: str | None,
                               post_challenge1: bool) -> E2ERoute:
    """Require C1 in S2/S3 and resolve residual uncertainty after it."""
    if mode not in ('random', 'random_voice'):
        return route
    if not post_challenge1:
        if route.decision == E2EDecision.ACCEPT:
            return _require_challenge1(route, reason=REASON_CASCADE_C1_REQUIRED)
        if (
            mode == "random"
            and route.decision == E2EDecision.DENY
            and route.reason in PRE_C1_HARD_DENY_REASONS
        ):
            return _require_challenge1(route, reason=REASON_PRE_C1_HARD_DENY_C1)
        return route
    route = enforce_same_identity_after_c1(route, identity=identity,
                                          expected_identity=expected_identity,
                                          post_challenge1=True)
    if route.decision != E2EDecision.ACCEPT:
        return route
    uncertain = route.pad_state == 'UNCERTAIN' or identity.state == IdentityState.UNCERTAIN
    if not uncertain:
        return route
    voice = mode == 'random_voice'
    return E2ERoute(decision=E2EDecision.CHALLENGE2_REQUIRED if voice else E2EDecision.DENY,
                    phase=E2EPhase.AWAITING_CHALLENGE2 if voice else E2EPhase.DENY,
                    reason='post_c1_still_uncertain', pad_state=route.pad_state,
                    identity_state=route.identity_state, identity_recognized=route.identity_recognized,
                    next_action='run_challenge2_voice' if voice else 'fail_closed_post_c1_uncertain',
                    joint_summary=route.joint_summary)


def route_after_challenge2(*, passed: bool, fail_reason: str = '', unavailable: bool = False) -> E2ERoute:
    """C2 is one attempt; unavailable is a fail-closed terminal denial."""
    decision = (E2EDecision.CHALLENGE2_UNAVAILABLE if unavailable else
                E2EDecision.ACCEPT if passed else E2EDecision.DENY)
    return E2ERoute(decision=decision,
                    phase=E2EPhase.CHALLENGE2_BLOCKED if unavailable else E2EPhase.ACCEPT if passed else E2EPhase.DENY,
                    reason='challenge2_passed' if passed and not unavailable else fail_reason or 'challenge2_failed',
                    pad_state='NOT_SPOOF', identity_state='SAME_EXPECTED_USER',
                    identity_recognized=passed and not unavailable,
                    next_action='accept' if passed and not unavailable else 'fail_closed_challenge2',
                    joint_summary='C2=PASS' if passed and not unavailable else 'C2=FAIL')


def apply_always_challenge1_route(
    route: E2ERoute,
    *,
    post_challenge1: bool,
) -> E2ERoute:
    """Fixed condition: run Challenge 1 even when pre-C1 evidence is confident.

    Wrapper outside ``route_after_pad_window`` — frozen routing untouched.
    Only upgrades direct ACCEPT (REAL + MATCH) to CHALLENGE1_REQUIRED pre-C1.
    """
    if post_challenge1:
        return route
    if route.decision != E2EDecision.ACCEPT:
        return route
    if route.reason != "joint_confident_real_and_match":
        return route
    return _require_challenge1(route, reason="always_c1_joint_confident_real_and_match")


def apply_pre_c1_hard_deny_post_c1(
    route: E2ERoute,
    *,
    mode: str,
    pre_c1_hard_deny_reason: str | None,
) -> E2ERoute:
    """Post-C1: a pre-C1 hard deny cannot be overturned by a passing gesture/window."""
    if mode != "random" or not pre_c1_hard_deny_reason:
        return route
    if route.decision in (
        E2EDecision.RETRY,
        E2EDecision.PENDING,
        E2EDecision.CHALLENGE1_REQUIRED,
        E2EDecision.CHALLENGE2_REQUIRED,
    ):
        return route
    return replace(
        route,
        decision=E2EDecision.DENY,
        phase=E2EPhase.DENY,
        reason=f"pre_c1_{pre_c1_hard_deny_reason}",
        next_action="fail_closed_pre_c1_hard_deny",
    )


def _require_challenge1(route: E2ERoute, *, reason: str) -> E2ERoute:
    jl = route.joint_summary or "PAD=REAL/MATCH"
    return E2ERoute(
        decision=E2EDecision.CHALLENGE1_REQUIRED,
        phase=E2EPhase.AWAITING_CHALLENGE1,
        reason=reason,
        pad_state=route.pad_state,
        identity_state=route.identity_state,
        identity_recognized=route.identity_recognized,
        next_action="run_challenge1",
        joint_summary=jl,
    )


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
        pad_u = (route.pad_state or "").upper() == "UNCERTAIN"
        id_u = route.identity_state == IdentityState.UNCERTAIN.value
        if pad_u and id_u:
            return _to_deny(REASON_PASSIVE_JOINT_UNCERTAIN)
        if id_u:
            return _to_deny(REASON_PASSIVE_IDENTITY_UNCERTAIN)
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
        "real_min": AUTH_PAD_REAL_MIN,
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
        "challenge1_policy": "on_pad_uncertain_or_identity_uncertain",
        "identity_confident_match_l2": IDENTITY_CONFIDENT_MATCH_L2,
        "identity_confident_match_status": IDENTITY_CONFIDENT_MATCH_STATUS,
    }
