"""Session-level JSONL audit for research E2E (logging only; no auth impact)."""

from __future__ import annotations

import argparse
import json
import secrets
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from attempt_logger import utc_now_iso
from challenge1_pose import HeadDirection

ATTACK_TYPES: tuple[str, ...] = (
    "none",
    "print",
    "replay",
    "phone",
    "mask",
    "unenrolled",
    "other",
    "photo_live_reader",
    "replay_voice",
)
INTERACTION_MODES: tuple[str, ...] = ("generic", "personalised")

REASON_STALE_C1 = "stale_challenge_response"

SESSION_RECORD_KEYS: tuple[str, ...] = (
    "session_id",
    "attempt_id",
    "start_utc",
    "end_utc",
    "mode",
    "interaction_mode",
    "challenge_plan",
    "c1_plan_session_id",
    "challenge_issued_utc",
    "c1_step_results",
    "retries",
    "timeouts",
    "final_decision",
    "reason",
    "total_ms",
    "time_to_decision_ms",
    "c1_ms",
    "pre_c1_pad_median",
    "post_c1_pad_median",
    "identity_median_l2",
    "matched_id",
    "reset_events",
    "labels",
    "c1_trigger_reasons",
    "c2_trigger_reasons",
)

from c2_voice import C2_LOG_DEFAULTS
SESSION_RECORD_KEYS = SESSION_RECORD_KEYS + tuple(C2_LOG_DEFAULTS)


def new_session_id() -> str:
    return uuid.uuid4().hex


def c1_result_is_stale(*, binding_session_id: str, current_session_id: str) -> bool:
    if not binding_session_id or not current_session_id:
        return False
    return binding_session_id != current_session_id


def plan_random_c1_instructions(
    n_steps: int,
    *,
    rng: secrets.SystemRandom | None = None,
) -> tuple[HeadDirection, ...]:
    from research_e2e_challenge1 import sample_instruction_sequence_research

    r = rng or secrets.SystemRandom()
    return sample_instruction_sequence_research(n_steps, rng=r)


def validate_attack_type(value: str | None) -> str:
    if value is None or value == "":
        return "none"
    low = value.strip().lower()
    if low not in ATTACK_TYPES:
        raise ValueError(
            f"attack-type must be one of {', '.join(ATTACK_TYPES)} (got {value!r})"
        )
    return low


def validate_interaction_mode(value: str | None) -> str:
    if value is None or value == "":
        return "generic"
    low = value.strip().lower()
    if low not in INTERACTION_MODES:
        raise ValueError(
            f"interaction-mode must be one of {', '.join(INTERACTION_MODES)} "
            f"(got {value!r})"
        )
    return low


def add_session_research_cli_args(parser: Any) -> None:
    """Register interaction + study labels (logging only)."""

    def _attack(v: str) -> str:
        try:
            return validate_attack_type(v)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    def _imode(v: str) -> str:
        try:
            return validate_interaction_mode(v)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    parser.add_argument(
        "--interaction-mode",
        type=_imode,
        default="generic",
        choices=list(INTERACTION_MODES),
        help="LOG ONLY: generic|personalised (no UI/voice/HUD effect)",
    )
    parser.add_argument(
        "--participant",
        default="",
        help="LOG ONLY: participant id for session jsonl",
    )
    parser.add_argument(
        "--attack-type",
        type=_attack,
        default="none",
        choices=list(ATTACK_TYPES),
        help="LOG ONLY: ground-truth attack category",
    )
    parser.add_argument(
        "--device",
        default="",
        help="LOG ONLY: capture device label",
    )
    parser.add_argument(
        "--lighting",
        default="",
        help="LOG ONLY: lighting condition label",
    )
    parser.add_argument(
        "--distance",
        default="",
        help="LOG ONLY: subject distance label",
    )
    parser.add_argument(
        "--occlusion",
        default="",
        help="LOG ONLY: occlusion label",
    )


@dataclass(frozen=True)
class SessionResearchLabels:
    scenario_label: str = ""
    participant: str = ""
    attack_type: str = "none"
    device: str = ""
    lighting: str = ""
    distance: str = ""
    occlusion: str = ""


def labels_from_args(args: Any) -> SessionResearchLabels:
    return SessionResearchLabels(
        scenario_label=str(getattr(args, "label", "") or ""),
        participant=str(getattr(args, "participant", "") or ""),
        attack_type=str(getattr(args, "attack_type", "none") or "none"),
        device=str(getattr(args, "device", "") or ""),
        lighting=str(getattr(args, "lighting", "") or ""),
        distance=str(getattr(args, "distance", "") or ""),
        occlusion=str(getattr(args, "occlusion", "") or ""),
    )


def make_reset_event(
    *,
    reason: str,
    old_session_id: str,
    new_session_id: str,
) -> dict[str, str]:
    return {
        "reason": str(reason),
        "old_session_id": str(old_session_id),
        "new_session_id": str(new_session_id),
        "timestamp": utc_now_iso(),
    }


def _enum_val(v: Any) -> str:
    if v is None:
        return ""
    return str(getattr(v, "value", v))


def _round(v: Any, nd: int = 4) -> Any:
    if v is None or v == "":
        return ""
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return ""


def build_session_attempt_record(
    attempt: Any,
    *,
    mode: str,
    interaction_mode: str,
    labels: SessionResearchLabels,
    final_decision: str,
    reason: str,
    retries: int = 0,
    timeouts: int = 0,
    c1_step_results: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ident = getattr(attempt, "identity", None)
    plan = getattr(attempt, "c1_planned_instructions", None) or ()
    challenge_sequence = ">".join(_enum_val(d) for d in plan)
    med_l2 = (
        getattr(ident, "median_distance", None)
        if ident is not None
        else getattr(attempt, "identity_median_l2", None)
    )
    rec: dict[str, Any] = {
        "session_id": str(getattr(attempt, "session_id", "") or ""),
        "attempt_id": str(getattr(attempt, "attempt_id", "") or ""),
        "start_utc": str(getattr(attempt, "session_start_utc", "") or ""),
        "end_utc": utc_now_iso(),
        "mode": str(mode),
        "interaction_mode": str(interaction_mode),
        "challenge_plan": challenge_sequence,
        "c1_plan_session_id": str(getattr(attempt, "c1_plan_session_id", "") or ""),
        "challenge_issued_utc": list(getattr(attempt, "challenge_issued_utc", []) or []),
        "c1_step_results": list(c1_step_results or getattr(attempt, "c1_step_results", []) or []),
        "retries": int(retries),
        "timeouts": int(timeouts),
        "final_decision": str(final_decision),
        "reason": str(reason),
        "total_ms": _round(getattr(attempt, "session_total_ms", None), 1),
        "time_to_decision_ms": _round(getattr(attempt, "time_to_decision_ms", None), 1),
        "c1_ms": _round(getattr(attempt, "c1_ms", None), 1),
        "pre_c1_pad_median": _round(getattr(attempt, "pre_c1_pad_median", None), 4),
        "post_c1_pad_median": (
            _round(getattr(attempt, "pad_median", None), 4)
            if getattr(attempt, "post_challenge1", False)
            else ""
        ),
        "identity_median_l2": _round(med_l2, 4),
        "matched_id": str(getattr(ident, "best_identity", None) or ""),
        "reset_events": list(getattr(attempt, "session_reset_events", []) or []),
        "labels": asdict(labels),
        "c1_trigger_reasons": list(getattr(attempt, "c1_trigger_reasons", []) or []),
        "c2_trigger_reasons": list(getattr(attempt, "c2_trigger_reasons", []) or []),
    }
    rec.update(C2_LOG_DEFAULTS)
    rec.update(getattr(attempt, "c2_fields", {}) or {})
    return rec


class SessionJsonlLogger:
    """Append one JSON object per line to ``sessions_YYYYMMDD.jsonl``."""

    def __init__(self, log_dir: Path | None, *, interaction_mode: str, labels: SessionResearchLabels):
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.interaction_mode = interaction_mode
        self.labels = labels
        self._lock = threading.Lock()

    def _path_for_today(self) -> Path | None:
        if self.log_dir is None:
            return None
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        return self.log_dir / f"sessions_{day}.jsonl"

    def write_attempt(
        self,
        attempt: Any,
        *,
        mode: str,
        final_decision: str,
        reason: str,
        retries: int = 0,
        timeouts: int = 0,
        c1_step_results: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        path = self._path_for_today()
        if path is None:
            return
        try:
            row = build_session_attempt_record(
                attempt,
                mode=mode,
                interaction_mode=self.interaction_mode,
                labels=self.labels,
                final_decision=final_decision,
                reason=reason,
                retries=retries,
                timeouts=timeouts,
                c1_step_results=c1_step_results,
            )
            line = json.dumps(row, ensure_ascii=False)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(line + "\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] session jsonl write failed: {exc}", flush=True)


def default_session_logger_from_args(args: Any) -> SessionJsonlLogger | None:
    # Match run_session CSV logging: missing or None attempt_log_dir => no writes (unit tests).
    log_dir = getattr(args, "attempt_log_dir", None)
    if log_dir is None:
        return None
    return SessionJsonlLogger(
        Path(log_dir),
        interaction_mode=validate_interaction_mode(getattr(args, "interaction_mode", "generic")),
        labels=labels_from_args(args),
    )


def incomplete_on_reset(final_at_utc: str | None) -> bool:
    return not bool(final_at_utc)
