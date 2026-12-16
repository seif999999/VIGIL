"""Thesis rule IDs (B2/B3 baseline vs S2+/S3+), disable switches, and per-rule ablation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from research_rule_sets import (
    B2_STEP_TIMEOUT_MS,
    PLUS_FACE_SCALE_MAX,
    PLUS_FACE_SCALE_BASELINE_FRAMES,
    PLUS_FACE_SCALE_MIN_CONSECUTIVE,
    PLUS_SAME_FACE_MIN_CONSECUTIVE,
    PLUS_STEP_TIMEOUT_MS,
    REASON_B2_FACE_CHANGED,
    REASON_PLUS_FACE_CHANGED,
    REASON_PLUS_FACE_SCALE,
    C1ConsumedFrame,
    C2EvidenceSnapshot,
    VERDICT_ACCEPT,
    VERDICT_DENY,
    _CHALLENGE_PHASES,
    _gesture_verdict,
    _plus_face_scale_fail,
    same_face_fail_reason,
)

# --- Rule registry (ADJUSTMENT = paper baseline param; NEW = our addition) ---

RULE_T004 = "T004"  # ADJUSTMENT: consecutive bad same-face frames (B2=1, S2+=2)
RULE_T009 = "T009"  # BASELINE (Firc): passive PAD veto during C2 (B3 and S3+)
RULE_T012 = "T012"  # ADJUSTMENT: C1 step timeout ms (B2=10s, S2+=18s)
RULE_T019 = "T019"  # ADJUSTMENT: max word errors (B3=0, S3+=2)
RULE_T164 = "T164"  # NEW: wrong-direction during C1 (S2+)
RULE_T165 = "T165"  # NEW: face-scale jump during C1 (S2+)
RULE_T166 = "T166"  # NEW: post-C1 recenter hold before S2+ PAD (not B2)
RULE_T167 = "T167"  # BASELINE (Firc): passive PAD window after C1 (B2 and S2+; B2 has no T166 gate)
RULE_T168 = "T168"  # NEW: exclude last sentence for same user (S3+ picker)
RULE_T169 = "T169"  # NEW: face-gap / speech-span coverage (S3+)
RULE_T170 = "T170"  # NEW: speech before challenge barrier (S3+)
RULE_T171 = "T171"  # NEW: minimum voiced ms during C2 (S3+)

RULE_KIND: dict[str, str] = {
    RULE_T004: "ADJUSTMENT",
    RULE_T009: "BASELINE_FIRC",
    RULE_T012: "ADJUSTMENT",
    RULE_T019: "ADJUSTMENT",
    RULE_T164: "NEW",
    RULE_T165: "NEW",
    RULE_T166: "NEW",
    RULE_T167: "BASELINE_FIRC",
    RULE_T168: "NEW",
    RULE_T169: "NEW",
    RULE_T170: "NEW",
    RULE_T171: "NEW",
}

RULE_FAIL_COLUMNS: tuple[str, ...] = tuple(
    f"rule_{rid}_fail" for rid in sorted(RULE_KIND)
)
RULE_RAW_COLUMNS: tuple[str, ...] = (
    "c1_turn_ms",
    "same_face_bad_max_consecutive",
    "same_face_bad_count",
    "c2_word_errors",
    "post_c1_pad_median_b2",
    "post_c1_pad_median_plus",
)

REASON_B2_POST_C1_PAD_SPOOF = "b2_post_c1_pad_spoof"
REASON_B2_POST_C1_PAD_UNCERTAIN = "b2_post_c1_pad_uncertain"
REASON_B2_POST_C1_PAD_INVALID = "b2_post_c1_pad_invalid"
REASON_B2_POST_C1_OK = "b2_post_c1_pad_real"


def parse_disable_rules(value: str | None) -> frozenset[str]:
    if not value or not str(value).strip():
        return frozenset()
    out: set[str] = set()
    for part in str(value).split(","):
        tok = part.strip().upper()
        if not tok:
            continue
        if not tok.startswith("T"):
            tok = f"T{tok}"
        if tok not in RULE_KIND:
            raise ValueError(f"Unknown rule id {tok!r} in --disable-rules")
        out.add(tok)
    return frozenset(out)


def rule_enabled(rule_id: str, disabled: frozenset[str]) -> bool:
    return rule_id not in disabled


def plus_same_face_min_consecutive(disabled: frozenset[str]) -> int:
    return 1 if not rule_enabled(RULE_T004, disabled) else PLUS_SAME_FACE_MIN_CONSECUTIVE


def plus_step_timeout_ms(disabled: frozenset[str]) -> float:
    return B2_STEP_TIMEOUT_MS if not rule_enabled(RULE_T012, disabled) else PLUS_STEP_TIMEOUT_MS


def plus_max_word_errors(disabled: frozenset[str]) -> int:
    return 0 if not rule_enabled(RULE_T019, disabled) else 2


def plus_enforce_wrong_direction(disabled: frozenset[str]) -> bool:
    return rule_enabled(RULE_T164, disabled)


def plus_enforce_face_scale(disabled: frozenset[str]) -> bool:
    return rule_enabled(RULE_T165, disabled)


def plus_enforce_recenter_before_post_c1_pad(disabled: frozenset[str]) -> bool:
    return rule_enabled(RULE_T166, disabled)


def b2_final_verdict_after_post_c1_pad(
    *,
    c1_b2_ok: bool,
    c1_b2_reason: str,
    pad_state: str,
    pad_median: float | None,
) -> tuple[str, str]:
    """T167 for B2: C1 B2 ok AND passive PAD window REAL."""
    if not c1_b2_ok:
        return VERDICT_DENY, c1_b2_reason or "challenge1_failed:unknown"
    st = (pad_state or "").upper()
    if st == "REAL":
        return VERDICT_ACCEPT, REASON_B2_POST_C1_OK
    if st == "SPOOF":
        return VERDICT_DENY, REASON_B2_POST_C1_PAD_SPOOF
    if st == "UNCERTAIN":
        return VERDICT_DENY, REASON_B2_POST_C1_PAD_UNCERTAIN
    return VERDICT_DENY, REASON_B2_POST_C1_PAD_INVALID


def needs_b2_post_c1_pad_collection(
    *,
    auth_mode: str,
    rules_shadow: bool,
    rules_set: str,
    c1_b2_accept: bool,
) -> bool:
    if auth_mode != "random" or not c1_b2_accept:
        return False
    return rules_shadow or rules_set == "baseline"


def _tri(val: bool | None) -> str:
    if val is None:
        return "NA"
    return "True" if val else "False"


@dataclass
class C1RuleAblation:
    rule_T004_fail: str = "NA"
    rule_T012_fail: str = "NA"
    rule_T164_fail: str = "NA"
    rule_T165_fail: str = "NA"
    rule_T166_fail: str = "NA"
    rule_T167_fail: str = "NA"
    c1_turn_ms: float | None = None
    same_face_bad_max_consecutive: int = 0
    same_face_bad_count: int = 0

    def as_columns(self) -> dict[str, str]:
        return {k: str(getattr(self, k)) for k in (
            "rule_T004_fail", "rule_T012_fail", "rule_T164_fail",
            "rule_T165_fail", "rule_T166_fail", "rule_T167_fail",
            "c1_turn_ms", "same_face_bad_max_consecutive", "same_face_bad_count",
        )}


@dataclass
class C2RuleAblation:
    rule_T009_fail: str = "NA"
    rule_T019_fail: str = "NA"
    rule_T168_fail: str = "NA"
    rule_T169_fail: str = "NA"
    rule_T170_fail: str = "NA"
    rule_T171_fail: str = "NA"
    c2_word_errors: int | None = None

    def as_columns(self) -> dict[str, str]:
        return {k: str(getattr(self, k) if k != "c2_word_errors" else ("" if self.c2_word_errors is None else self.c2_word_errors))
                for k in ("rule_T009_fail", "rule_T019_fail", "rule_T168_fail",
                          "rule_T169_fail", "rule_T170_fail", "rule_T171_fail", "c2_word_errors")}


@dataclass
class RuleAblationLog:
    c1: C1RuleAblation = field(default_factory=C1RuleAblation)
    c2: C2RuleAblation = field(default_factory=C2RuleAblation)
    post_c1_pad_median_b2: str = ""
    post_c1_pad_median_plus: str = ""

    def all_columns(self) -> dict[str, str]:
        out: dict[str, str] = {}
        out.update(self.c1.as_columns())
        out.update(self.c2.as_columns())
        out["post_c1_pad_median_b2"] = self.post_c1_pad_median_b2
        out["post_c1_pad_median_plus"] = self.post_c1_pad_median_plus
        for col in RULE_FAIL_COLUMNS:
            if col not in out:
                out[col] = "NA"
        return out


def _c1_same_face_stats(
    frames: Sequence[C1ConsumedFrame],
    *,
    expected_identity: str | None,
    matrices: Mapping[str, Any],
) -> tuple[int, int]:
    max_run = bad_count = run = 0
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES:
            continue
        bad = same_face_fail_reason(
            fr.embedding,
            expected_identity=expected_identity,
            matrices=matrices,
            for_b2=False,
        )
        if bad:
            bad_count += 1
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return max_run, bad_count


def _c1_wrong_direction_fail(frames: Sequence[C1ConsumedFrame]) -> bool:
    from challenge1_pose import PoseThresholds, direction_deltas, direction_progress

    if not frames:
        return False
    direction = frames[0].direction
    thr = PoseThresholds(step_timeout_ms=PLUS_STEP_TIMEOUT_MS)
    for fr in frames:
        if fr.phase not in _CHALLENGE_PHASES or fr.baseline is None or fr.pose is None:
            continue
        d_yaw, d_pitch = direction_deltas(fr.baseline, fr.pose)
        _p, _r, wrong = direction_progress(fr.direction, d_yaw, d_pitch, thr)
        if wrong:
            return True
    return False


def evaluate_c1_rule_ablation(
    frames: Sequence[C1ConsumedFrame],
    *,
    expected_identity: str | None,
    matrices: Mapping[str, Any],
    disabled: frozenset[str],
    passed_ms: float | None = None,
    plus_first_fail_reason: str = "",
) -> C1RuleAblation:
    """Independent per-rule C1 signals for offline ablation (logging only, no verdict change).

    T004: raw max consecutive bad same-face frames (B2 denies at >=1, S2+ at >=2).
    T012: c1_turn_ms = time the live session saw the turn held (B2 deadline 10 s, S2+ 18 s);
          fail = turn not held within the S2+ deadline.
    T164/T165: evaluated on every challenge frame independently of which rule fired first.
    T166/T167: post-C1, filled by the runner (recenter outcome, B2 PAD window).
    """
    out = C1RuleAblation()
    challenge = [f for f in frames if f.phase in _CHALLENGE_PHASES]
    if not challenge:
        return out
    out.c1_turn_ms = passed_ms
    max_run, bad_n = _c1_same_face_stats(frames, expected_identity=expected_identity, matrices=matrices)
    out.same_face_bad_max_consecutive = max_run
    out.same_face_bad_count = bad_n
    out.rule_T004_fail = _tri(max_run >= PLUS_SAME_FACE_MIN_CONSECUTIVE)
    out.rule_T012_fail = _tri(passed_ms is None or passed_ms > PLUS_STEP_TIMEOUT_MS)
    out.rule_T164_fail = _tri(
        _c1_wrong_direction_fail(frames) or plus_first_fail_reason == "wrong_direction"
    )
    scale, _ = _plus_face_scale_fail(frames)
    out.rule_T165_fail = _tri(scale is not None)
    return out


def evaluate_c2_rule_ablation(
    snap: C2EvidenceSnapshot,
    *,
    disabled: frozenset[str],
    pad_spoof_during_speech: bool = False,
    last_sentence_violation: bool = False,
    speech_ms_min: int = 1500,
) -> C2RuleAblation:
    out = C2RuleAblation()
    out.c2_word_errors = snap.word_errors
    if rule_enabled(RULE_T009, disabled):
        out.rule_T009_fail = _tri(pad_spoof_during_speech or snap.pad_spoof_veto)
    if rule_enabled(RULE_T019, disabled) and snap.word_errors is not None:
        out.rule_T019_fail = _tri(snap.word_errors > plus_max_word_errors(disabled))
    if rule_enabled(RULE_T168, disabled):
        out.rule_T168_fail = _tri(last_sentence_violation)
    if rule_enabled(RULE_T169, disabled):
        gap_fail = snap.max_face_gap_s is not None and snap.max_face_gap_s > 1.0
        out.rule_T169_fail = _tri(gap_fail or not snap.face_coverage_ok)
    if rule_enabled(RULE_T170, disabled):
        out.rule_T170_fail = _tri(snap.response_before_challenge)
    if rule_enabled(RULE_T171, disabled):
        out.rule_T171_fail = _tri(snap.ended_by_silence and 0 < snap.speech_ms < speech_ms_min)
    return out


def merge_rule_ablation_columns(*parts: Mapping[str, str]) -> dict[str, str]:
    base = {c: "NA" for c in RULE_FAIL_COLUMNS}
    base.update({c: "" for c in RULE_RAW_COLUMNS})
    for part in parts:
        base.update({k: str(v) for k, v in part.items() if k in base or k.startswith("rule_")})
    return base