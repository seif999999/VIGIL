"""Per-attempt CSV log for the VIGIL research E2E runner (and Webots demo).

One row per *finished* attempt (ACCEPT / DENY / CHALLENGE2_UNAVAILABLE, or
INCOMPLETE when the session ended or was reset mid-attempt). Intermediate
RETRY windows are counted in ``retries``; they are never a final decision.

``deny_kind`` separates the reasons behind a DENY so that "no usable face
evidence" is never counted as a spoof detection:

    spoof             PAD said SPOOF (reason ``pad_spoof``)
    unknown_identity  FaceNet confidently UNKNOWN (``unknown_identity``)
    no_face           PAD INVALID/ERROR or passive no usable face (``no_face``)
    uncertain         passive PAD/identity UNCERTAIN (``passive_pad_uncertain``,
                      ``passive_identity_uncertain``, ``passive_joint_uncertain``)
    challenge_fail    Challenge 1 failed, or C2 unavailable after C1
    other             anything else (e.g. identity_unavailable, pose recenter)

Pure logging: no thresholds, no pipeline imports, no image/embedding data.
"""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCENARIO_LABELS: tuple[str, ...] = (
    "REAL",
    "UNENROLLED",
    "PRINT",
    "MOVING_PRINT",
    "SCREEN",
)

DENY_SPOOF = "spoof"
DENY_UNKNOWN_IDENTITY = "unknown_identity"
DENY_NO_FACE = "no_face"
DENY_CHALLENGE_FAIL = "challenge_fail"
DENY_UNCERTAIN = "uncertain"
DENY_OTHER = "other"
DENY_KINDS: tuple[str, ...] = (
    DENY_SPOOF,
    DENY_UNKNOWN_IDENTITY,
    DENY_NO_FACE,
    DENY_CHALLENGE_FAIL,
    DENY_UNCERTAIN,
    DENY_OTHER,
)

FINAL_INCOMPLETE = "INCOMPLETE"
_NON_DENY_FINALS = {"ACCEPT", FINAL_INCOMPLETE, "PENDING", "RETRY", ""}

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "attempt_logs"


def classify_deny_kind(final_decision: str, reason: str) -> str:
    """Map (final decision, route reason) to a ``deny_kind`` ('' if not a deny)."""
    fd = (final_decision or "").upper()
    if fd in _NON_DENY_FINALS:
        return ""
    r = (reason or "").lower()
    if r == "pad_spoof" or r.startswith("challenge1_spoof"):
        return DENY_SPOOF
    if r in (
        "passive_pad_uncertain",
        "passive_identity_uncertain",
        "passive_joint_uncertain",
        "post_c1_still_uncertain",
    ):
        return DENY_UNCERTAIN
    if r in ("unknown_identity", "identity_changed_after_c1"):
        return DENY_UNKNOWN_IDENTITY
    if r == "no_face" or r.startswith(("pad_invalid", "pad_error")):
        return DENY_NO_FACE
    if r.startswith("challenge1_failed") or "challenge_2_not_implemented" in r:
        return DENY_CHALLENGE_FAIL
    if fd == "CHALLENGE2_UNAVAILABLE":
        return DENY_CHALLENGE_FAIL
    if r in ('wrong_words', 'wrong_speaker', 'no_lip_sync', 'no_speech', 'timeout',
             'no_voice_enrollment', 'models_unavailable', 'tts_unavailable', 'analysis_error',
             'analysis_timeout', 'audio_error', 'capture_error', 'response_before_challenge'):
        return DENY_CHALLENGE_FAIL
    return DENY_OTHER


@dataclass
class AttemptRecord:
    timestamp: str = ""
    attempt_id: str = ""
    mode: str = "challenge"
    c1_steps: int | str = ""
    final_decision: str = ""
    deny_kind: str = ""
    reason: str = ""
    windows: int | str = ""
    pad_state: str = ""
    pad_median: float | str = ""
    identity_state: str = ""
    matched_id: str = ""
    decision_L2: float | str = ""
    c1_sequence: str = ""
    c1_result: str = ""
    retries: int | str = ""
    duration_s: float | str = ""
    webots_connected: bool | str = ""
    scenario_label: str = ""
    pre_c1_pad_median: float | str = ""
    pre_c1_hard_deny_reason: str = ""
    post_c1_pad_median: float | str = ""
    c1_trigger_reasons: str = ""
    c2_trigger_reasons: str = ""
    c2_triggered: bool = False
    c2_passed: bool = False
    c2_sentence_id: Any = ""
    c2_sentence: str = ""
    c2_issued_utc: str = ""
    c2_response_start_utc: str = ""
    c2_response_end_utc: str = ""
    c2_asr_text: str = ""
    c2_word_errors: Any = ""
    c2_pad_backend: str = "fasnet"
    c2_pad_hypoc_median: Any = None
    c2_pad_hypoc_n: int = 0
    c2_pad_hypoc_threshold: Any = None
    c2_wer: Any = ""
    c2_speaker_score: Any = ""
    c2_speaker_best_other: Any = ""
    c2_speaker_best_other_score: Any = ""
    c2_lipsync_score: Any = ""
    c2_lipsync_lag_ms: Any = ""
    c2_speech_ms: int = 0
    c2_pad_median: Any = ""
    c2_l2_median: Any = ""
    c2_words_ok: bool = False
    c2_speaker_ok: bool = False
    c2_lipsync_ok: bool = False
    c2_face_ok: bool = False
    c2_timings_ms: str = ""
    c2_ms: Any = ""
    c2_fail_reason: str = ""
    c2_error: str = ""
    c2_decision: str = ""
    c2_availability: str = ""
    c2_threshold_status: str = ""
    c2_mic: str = ""
    pad_backend: str = "fasnet"
    pad_hypoc_median: Any = None
    pad_hypoc_threshold: Any = None


COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(AttemptRecord))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def validate_label(value: str | None) -> str:
    """argparse ``type=``: '' for no label, else one of SCENARIO_LABELS."""
    if value is None or value == "":
        return ""
    up = value.strip().upper()
    if up not in SCENARIO_LABELS:
        raise ValueError(
            f"label must be one of {', '.join(SCENARIO_LABELS)} (got {value!r})"
        )
    return up


def add_cli_args(parser: Any) -> None:
    """Register ``--label`` and ``--attempt-log-dir`` on an argparse parser."""
    import argparse

    def _label(v: str) -> str:
        try:
            return validate_label(v)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    parser.add_argument(
        "--label",
        type=_label,
        default="",
        metavar="|".join(SCENARIO_LABELS),
        help="Ground-truth scenario label written to every attempt row",
    )
    parser.add_argument(
        "--attempt-log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory for the per-attempt CSV (attempts_YYYYMMDD.csv)",
    )


def _none_to_blank(v: Any) -> Any:
    return "" if v is None else v


def _round(v: Any, nd: int) -> Any:
    if v is None or v == "":
        return ""
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return ""


def _enum_value(v: Any) -> str:
    if v is None:
        return ""
    return str(getattr(v, "value", v))


def _pad_state_text(v: Any) -> str:
    s = str(v or "")
    return "" if s == "—" else s  # runner uses an em dash for "no window yet"


def record_from_attempt(
    attempt: Any,
    *,
    mode: str,
    c1_steps: int | None,
    c1_sequence: Sequence[Any] = (),
    c1_result: str = "",
    retries: int = 0,
    windows: int | None = None,
    duration_s: float | None = None,
    webots_connected: bool = False,
    scenario_label: str = "",
    final_decision: str | None = None,
    reason: str | None = None,
) -> AttemptRecord:
    """Build a row from the runner's AttemptState (duck-typed, read-only).

    ``windows``/``retries``/``duration_s`` are passed explicitly: the runner's
    ``windows_completed`` is cumulative across resets and ``invalid_retries``
    is zeroed after Challenge 1, so neither is a reliable per-attempt value.
    """
    fd = final_decision if final_decision is not None else _enum_value(
        getattr(attempt, "last_decision", "")
    )
    rs = reason if reason is not None else str(getattr(attempt, "last_reason", ""))
    ident = getattr(attempt, "identity", None)
    record = AttemptRecord(
        timestamp=utc_now_iso(),
        attempt_id=str(getattr(attempt, "attempt_id", "")),
        mode=mode,
        c1_steps="" if c1_steps is None else int(c1_steps),
        final_decision=fd,
        deny_kind=classify_deny_kind(fd, rs),
        reason=rs,
        windows="" if windows is None else int(windows),
        pad_backend=getattr(attempt, "pad_backend", "fasnet"),
        pad_hypoc_median=getattr(attempt, "pad_median", None) if getattr(attempt, "pad_backend", "fasnet") == "hypoc" else None,
        pad_hypoc_threshold=getattr(attempt, "pad_hypoc_threshold", None),
        pad_state=_pad_state_text(getattr(attempt, "pad_state", "")),
        pad_median=_round(getattr(attempt, "pad_median", None), 4),
        identity_state=_enum_value(getattr(ident, "state", None)),
        matched_id=_none_to_blank(getattr(ident, "best_identity", None)),
        decision_L2=_round(getattr(ident, "decision_distance", None), 4),
        c1_sequence=">".join(_enum_value(d) for d in c1_sequence),
        c1_result=c1_result,
        retries=int(retries),
        duration_s=_round(duration_s, 2),
        webots_connected=bool(webots_connected),
        scenario_label=scenario_label,
        pre_c1_pad_median=_round(getattr(attempt, "pre_c1_pad_median", None), 4),
        pre_c1_hard_deny_reason=_none_to_blank(
            getattr(attempt, "pre_c1_hard_deny_reason", None)
        ),
        post_c1_pad_median=(
            _round(getattr(attempt, "pad_median", None), 4)
            if getattr(attempt, "post_challenge1", False)
            else ""
        ),
    )
    for name, value in (getattr(attempt, "c2_fields", {}) or {}).items():
        if name in COLUMNS and name.startswith('c2_'):
            setattr(record, name, json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else _none_to_blank(value))
    record.c1_trigger_reasons = json.dumps(getattr(attempt, 'c1_trigger_reasons', []))
    record.c2_trigger_reasons = json.dumps(getattr(attempt, 'c2_trigger_reasons', []))
    return record


class AttemptLogger:
    """Append-only, thread-safe CSV writer (one file per UTC day)."""

    def __init__(self, log_dir: Path | str = DEFAULT_LOG_DIR) -> None:
        self.log_dir = Path(log_dir)
        self._lock = threading.Lock()

    def path_for(self, when: datetime | None = None) -> Path:
        d = (when or datetime.now(timezone.utc)).strftime("%Y%m%d")
        return self.log_dir / f"attempts_{d}.csv"

    @staticmethod
    def _header_matches(path: Path) -> bool:
        try:
            with path.open("r", newline="", encoding="utf-8") as f:
                first = next(csv.reader(f), [])
        except OSError:
            return False
        return tuple(first) == COLUMNS

    def _compatible_path(self, path: Path) -> Path:
        """Never append to a CSV whose header differs from COLUMNS.

        A mismatching existing file is left untouched; rows go to
        ``<stem>_2.csv`` (next free suffix, or the first matching one).
        """
        if not path.exists() or path.stat().st_size == 0:
            return path
        if self._header_matches(path):
            return path
        n = 2
        while True:
            cand = path.with_name(f"{path.stem}_{n}{path.suffix}")
            if not cand.exists() or cand.stat().st_size == 0 or self._header_matches(cand):
                return cand
            n += 1

    def write(self, record: AttemptRecord, *, when: datetime | None = None) -> Path:
        path = self.path_for(when)
        row = asdict(record)
        if not row["timestamp"]:
            row["timestamp"] = utc_now_iso()
        with self._lock:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path = self._compatible_path(path)
            new_file = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                if new_file:
                    w.writeheader()
                w.writerow(row)
                f.flush()
        return path
