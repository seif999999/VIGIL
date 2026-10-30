"""Research-only FaceNet evidence continuity before ACCEPT.

Addresses confirmed failure mode (post-R-reset windows #5/#6):
  one early MATCH under thr 9.0, then 23–27 consecutive invalid
  DeepFace extracts → window still ACCEPT via min-L2 aggregation.

Rules (fail-closed; do NOT change MATCH_THRESHOLD):
  - Require a minimum count of *valid* FaceNet evaluations in the PAD window.
  - Require the trailing N valid evaluations to be MATCH to the same identity.
  - Reject when candidate identity switches within the window.
  - Reject when the newest valid FaceNet sample is too old vs current frame
    (face lost / subject left while early MATCH still drives ACCEPT).

These are evidence-freshness / continuity gates — not new L2 thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from facenet_identity import MATCH_THRESHOLD

ContinuityStatus = Literal[
    "ok",
    "insufficient_valid",
    "insufficient_independent",
    "trailing_mismatch",
    "identity_switch",
    "stale_tail",
]


@dataclass(frozen=True)
class ContinuityConfig:
    min_valid_facenet: int = 5
    min_trailing_match: int = 3
    # Max frames between last valid FaceNet eval and window end (inclusive gap).
    max_tail_age_frames: int = 8
    match_threshold: float = MATCH_THRESHOLD
    # Duplicate camera/buffer frames must not inflate independent evidence.
    require_independent_evidence: bool = True


@dataclass(frozen=True)
class ContinuityAssessment:
    status: ContinuityStatus
    reason: str
    n_valid: int
    n_trailing_match: int
    identity: str | None
    tail_age_frames: int | None
    n_independent: int | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _is_match(l2: float | None, threshold: float) -> bool:
    return l2 is not None and float(l2) < float(threshold)


def _evidence_independence_key(e: dict[str, Any]) -> tuple[Any, ...]:
    """Key used to collapse duplicate camera/buffer FaceNet evals."""
    h = e.get("crop_sha256_12")
    if h:
        return ("hash", str(h))
    l2 = e.get("l2")
    norm = e.get("embed_norm")
    if l2 is not None and norm is not None:
        return ("ln", round(float(l2), 3), round(float(norm), 2))
    seq = e.get("frame_seq")
    return ("seq", seq)


def independent_facenet_evals(evals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep first occurrence of each independent evidence key (order preserved)."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for e in evals:
        k = _evidence_independence_key(e)
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    return out


def assess_facenet_continuity(
    evals: list[dict[str, Any]],
    *,
    window_end_frame_seq: int | None = None,
    config: ContinuityConfig | None = None,
) -> ContinuityAssessment:
    """Assess ordered FaceNet eval records for ACCEPT eligibility.

    Each eval dict may include: ``l2``, ``cand`` / ``best_identity``,
    ``frame_seq``, ``recognized``, ``crop_sha256_12``, ``embed_norm``.
    Invalid omitted evals should simply be absent from this list.
    Duplicate camera frames (same crop hash or identical L2+norm) do not
    count as independent evidence toward ``min_valid_facenet``.
    """
    cfg = config or ContinuityConfig()
    raw_n = len(evals)
    work = (
        independent_facenet_evals(evals)
        if cfg.require_independent_evidence
        else list(evals)
    )
    n = len(work)
    if raw_n < int(cfg.min_valid_facenet):
        return ContinuityAssessment(
            status="insufficient_valid",
            reason=(
                f"valid_facenet={raw_n}<{cfg.min_valid_facenet} "
                "(reject early-single-match ACCEPT)"
            ),
            n_valid=raw_n,
            n_trailing_match=0,
            identity=None,
            tail_age_frames=None,
            n_independent=n,
        )
    if cfg.require_independent_evidence and n < int(cfg.min_valid_facenet):
        return ContinuityAssessment(
            status="insufficient_independent",
            reason=(
                f"independent_facenet={n}<{cfg.min_valid_facenet} "
                f"(raw_valid={raw_n}; duplicate camera/buffer frames collapsed)"
            ),
            n_valid=raw_n,
            n_trailing_match=0,
            identity=None,
            tail_age_frames=None,
            n_independent=n,
        )

    identities: list[str] = []
    for e in work:
        cand = e.get("cand") or e.get("best_identity") or e.get("identity")
        if cand:
            identities.append(str(cand))
    uniq = sorted(set(identities))
    if len(uniq) > 1:
        return ContinuityAssessment(
            status="identity_switch",
            reason=f"identity_switch_in_window:{uniq}",
            n_valid=raw_n,
            n_trailing_match=0,
            identity=None,
            tail_age_frames=None,
            n_independent=n,
        )

    primary = uniq[0] if uniq else None
    trail_n = min(int(cfg.min_trailing_match), n)
    trailing = work[-trail_n:]
    n_trail_ok = 0
    for e in trailing:
        l2 = e.get("l2")
        cand = e.get("cand") or e.get("best_identity") or e.get("identity")
        if primary is not None and cand is not None and str(cand) != primary:
            return ContinuityAssessment(
                status="identity_switch",
                reason=f"trailing_cand_mismatch:{cand}!={primary}",
                n_valid=raw_n,
                n_trailing_match=n_trail_ok,
                identity=primary,
                tail_age_frames=None,
                n_independent=n,
            )
        if _is_match(l2 if l2 is None else float(l2), cfg.match_threshold):
            n_trail_ok += 1
        else:
            return ContinuityAssessment(
                status="trailing_mismatch",
                reason=(
                    f"trailing_match={n_trail_ok}/{trail_n} "
                    f"last_L2={l2} thr={cfg.match_threshold}"
                ),
                n_valid=raw_n,
                n_trailing_match=n_trail_ok,
                identity=primary,
                tail_age_frames=None,
                n_independent=n,
            )

    tail_age: int | None = None
    if window_end_frame_seq is not None and work:
        last_seq = work[-1].get("frame_seq")
        if last_seq is not None:
            tail_age = int(window_end_frame_seq) - int(last_seq)
            if tail_age > int(cfg.max_tail_age_frames):
                return ContinuityAssessment(
                    status="stale_tail",
                    reason=(
                        f"last_valid_facenet_age_frames={tail_age}>"
                        f"{cfg.max_tail_age_frames} "
                        "(face lost / subject left after early MATCH)"
                    ),
                    n_valid=raw_n,
                    n_trailing_match=n_trail_ok,
                    identity=primary,
                    tail_age_frames=tail_age,
                    n_independent=n,
                )

    return ContinuityAssessment(
        status="ok",
        reason="ok",
        n_valid=raw_n,
        n_trailing_match=n_trail_ok,
        identity=primary,
        tail_age_frames=tail_age,
        n_independent=n,
    )
