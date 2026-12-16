"""Replay robot_eval recordings through live_research_e2e_auth.py in --shadow mode."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from evaluate_sessions import PRESENTATION_ATTACKS, wilson_interval
from identity_switch import identity_backend_from_meta, normalize_identity_backend
from live_enrollment import DEFAULT_LIVE_ENROLLMENTS_PATH
from robot_mic import OPEN_GUARD_S
from research_thesis_rules import RULE_FAIL_COLUMNS, RULE_RAW_COLUMNS
from session_research_log import validate_attack_type

MODE_FILTERS = ("passive", "random", "random_voice", "voice_only")
VOICE_MODES = frozenset({"random_voice", "voice_only"})
RUNNER = Path(__file__).with_name("live_research_e2e_auth.py")
DEFAULT_CORRECTIONS = (
    Path(__file__).resolve().parent.parent
    / "robot_eval_20261209"
    / "label_corrections.txt"
)
RESULT_FIELDS = (
    "attempt_id",
    "repeat_idx",
    "day",
    "participant",
    "scenario_label",
    "attack_type",
    "label",
    "mode",
    "direction_replay",
    "direction_original",
    "verdict_b2",
    "verdict_b2_reason",
    "verdict_b3",
    "verdict_b3_reason",
    "verdict_plus",
    "verdict_plus_reason",
    "final_decision",
    "plus_first_fail_reason",
    "frames_kept",
    "frames_total",
    "run_seconds",
    "exit_code",
    "log_dir",
    "error",
    "c2_forced_sentence_id",
    "lead_s",
    "orig_asr_text",
    "replay_asr_text",
    "replay_onset_s",
    "live_c2_fail_reason",
    "replay_c2_fail_reason",
    "live_final_decision",
) + RULE_FAIL_COLUMNS + RULE_RAW_COLUMNS


@dataclass(frozen=True)
class AttemptRef:
    attempt_id: str
    record_dir: Path
    day: str
    meta: dict


def parse_label_corrections(path: Path | None) -> dict[str, tuple[str, str, str, str]]:
    """session_id -> (hhmmss, scenario, attack_type, participant)."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, tuple[str, str, str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"^([0-9a-f]{32}) (\d\d:\d\d:\d\d) -> (\w+) (\w+) (\w+)\s*$",
            line,
        )
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5))
            continue
        # 12-07 format: "<id prefix> (hh:mm:ss UTC) logged X/y -> actually SCEN/atk (...)"
        m2 = re.match(r"^([0-9a-f]{8,32}) \((\d\d:\d\d:\d\d) UTC\) logged \S+ -> actually (\w+)/(\w+)", line)
        if m2:
            out[m2.group(1)] = (m2.group(2), m2.group(3), m2.group(4), "")
    return out


def _short_correction_matches(attempt_id: str, key: str) -> bool:
    if len(key) >= 32:
        return attempt_id == key
    return attempt_id.startswith(key) or attempt_id.endswith(key)


def resolve_correction_key(
    attempt_id: str,
    corrections: dict[str, tuple[str, str, str, str]],
) -> str | None:
    if attempt_id in corrections:
        return attempt_id
    matches = [
        k for k in corrections if len(k) < 32 and _short_correction_matches(attempt_id, k)
    ]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous label correction for attempt {attempt_id}: "
            f"short keys {matches!r} each match as prefix or suffix"
        )
    return matches[0] if matches else None


def validate_correction_keys(
    attempts: list[AttemptRef],
    corrections: dict[str, tuple[str, str, str, str]],
) -> None:
    """Fail fast when a short correction key maps to multiple collected attempts."""
    for key in corrections:
        if len(key) >= 32:
            continue
        matched = [
            ref.attempt_id
            for ref in attempts
            if _short_correction_matches(ref.attempt_id, key)
        ]
        if len(matched) > 1:
            raise ValueError(
                f"Ambiguous label correction key {key!r}: matches attempts {matched}"
            )


# 'friend' meant Ramy only on 12-09; on 12-14 'friend' = unenrolled friends (ArcFace .82+ to ramy).
FRIEND_IS_RAMY_DAYS = frozenset({"20261209"})


def _meta_day(meta: dict) -> str:
    attempt_id = str(meta.get("attempt_id") or "")
    if len(attempt_id) >= 10 and attempt_id[4] == "-":
        return attempt_id[:10].replace("-", "")
    return ""


def _map_friend(part: str, day: str) -> str:
    return "ramy" if part == "friend" and day in FRIEND_IS_RAMY_DAYS else part


def corrected_labels(
    meta: dict,
    attempt_id: str,
    corrections: dict[str, tuple[str, str, str, str]],
    day: str | None = None,
) -> tuple[str, str, str]:
    labels = dict(meta.get("labels") or {})
    day = day if day else _meta_day(meta)
    key = resolve_correction_key(attempt_id, corrections)
    if key is not None:
        _hhmmss, scen, atk, part = corrections[key]
        if not part:
            part = _map_friend(str(labels.get("participant") or ""), day)
        return scen, atk, part
    part = _map_friend(str(labels.get("participant") or ""), day)
    return (
        str(labels.get("scenario_label") or ""),
        str(labels.get("attack_type") or "none"),
        part,
    )


def infer_day(record_dir: Path, meta: dict) -> str:
    for part in record_dir.parts:
        if part.startswith("robot_eval_") and len(part) >= len("robot_eval_YYYYMMDD"):
            return part.replace("robot_eval_", "")[:8]
    attempt_id = str(meta.get("attempt_id") or "")
    if len(attempt_id) >= 10 and attempt_id[4] == "-":
        return attempt_id[:10].replace("-", "")
    return ""


def collect_attempts(
    inputs: list[Path],
    *,
    mode_filter: set[str] | None,
    only_prefixes: tuple[str, ...],
) -> list[AttemptRef]:
    roots: list[Path] = []
    for raw in inputs:
        path = raw.expanduser().resolve()
        if (path / "meta.json").is_file():
            roots.append(path)
        elif path.is_dir():
            roots.extend(
                sorted(p for p in path.iterdir() if (p / "meta.json").is_file())
            )
        else:
            raise ValueError(f"Not a record folder or records directory: {path}")
    seen: dict[str, AttemptRef] = {}
    for record_dir in roots:
        meta = json.loads((record_dir / "meta.json").read_text(encoding="utf-8"))
        attempt_id = str(meta.get("session_id") or record_dir.name)
        if only_prefixes and not any(attempt_id.startswith(p) for p in only_prefixes):
            continue
        mode = str(meta.get("mode") or "")
        if mode_filter and mode not in mode_filter:
            continue
        ref = AttemptRef(
            attempt_id=attempt_id,
            record_dir=record_dir,
            day=infer_day(record_dir, meta),
            meta=meta,
        )
        seen[attempt_id] = ref
    return [seen[k] for k in sorted(seen)]


def _parse_utc(ts: str) -> datetime | None:
    text = (ts or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _utc_delta_s(start: str, end: str) -> float | None:
    t0 = _parse_utc(start)
    t1 = _parse_utc(end)
    if t0 is None or t1 is None:
        return None
    return (t1 - t0).total_seconds()


def read_record_c2_events(record_dir: Path) -> dict[str, str | int | float | None]:
    """Original C2 timing and sentence from research recording events.jsonl."""
    out: dict[str, str | int | float | None] = {
        "sentence_id": None,
        "issued_utc": "",
        "response_start_utc": "",
        "response_end_utc": "",
        "original_onset_s": None,
        "response_span_s": None,
        "orig_asr_text": "",
        "live_c2_fail_reason": "",
    }
    events_path = record_dir / "events.jsonl"
    if not events_path.is_file():
        return out
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ev = row.get("event")
        if ev in ("c2_issued", "c2_sentence_issued") and row.get("sentence_id") is not None:
            if out["sentence_id"] is None:
                out["sentence_id"] = int(row["sentence_id"])
        if ev == "c2_issued" and row.get("utc"):
            out["issued_utc"] = str(row["utc"])
        elif ev == "c2_sentence_issued" and not out["issued_utc"] and row.get("utc"):
            out["issued_utc"] = str(row["utc"])
        if ev == "c2_response_start" and row.get("utc"):
            out["response_start_utc"] = str(row["utc"])
        if ev == "c2_response_end" and row.get("utc"):
            out["response_end_utc"] = str(row["utc"])
        if ev == "c2_result":
            fields = row.get("fields") or {}
            if fields.get("c2_asr_text") is not None:
                out["orig_asr_text"] = str(fields.get("c2_asr_text") or "")
            reason = row.get("fail_reason") or fields.get("c2_fail_reason")
            if reason is not None:
                out["live_c2_fail_reason"] = str(reason or "")
    issued = str(out["issued_utc"] or "")
    if issued and out["response_start_utc"]:
        out["original_onset_s"] = _utc_delta_s(issued, str(out["response_start_utc"]))
    if issued and out["response_end_utc"]:
        out["response_span_s"] = _utc_delta_s(issued, str(out["response_end_utc"]))
    return out


def wav_duration_s(path: Path) -> float | None:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as fh:
            rate = fh.getframerate()
            if rate <= 0:
                return None
            return fh.getnframes() / float(rate)
    except wave.Error:
        return None


def replay_onset_s(session_row: dict | None) -> float | None:
    if not session_row:
        return None
    issued = str(session_row.get("c2_issued_utc") or "")
    start = str(session_row.get("c2_response_start_utc") or "")
    if not issued or not start:
        return None
    return _utc_delta_s(issued, start)


def voice_replay_error_flags(
    *,
    mode: str,
    has_audio: bool,
    c2_events: dict[str, str | int | float | None],
    audio_path: Path | None,
    lead_s: float,
) -> list[str]:
    if mode not in VOICE_MODES:
        return []
    flags: list[str] = []
    if not has_audio:
        flags.append("no_audio")
        return flags
    span = c2_events.get("response_span_s")
    wav_len = wav_duration_s(audio_path) if audio_path else None
    if c2_events.get("sentence_id") is None:
        flags.append("no_c2_issued")
    # Live robot-mic timing includes OPEN_GUARD_S before speech; replay prepends lead silence instead.
    if lead_s <= 0:
        onset = c2_events.get("original_onset_s")
        if onset is not None and float(onset) >= 0.05:
            flags.append("audio_offset_unknown")
        elif span is not None and wav_len is not None and wav_len + lead_s < float(span) - 0.05:
            flags.append("audio_offset_unknown")
    return flags


def live_session_row(record_dir: Path, meta: dict) -> dict | None:
    session_id = str(meta.get("session_id") or record_dir.name)
    eval_root = record_dir.parent.parent
    logs_dir = eval_root / "logs"
    if not logs_dir.is_dir():
        return None
    for path in sorted(logs_dir.glob("sessions_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("session_id") or "") == session_id:
                return row
    return None


def original_c1_direction(record_dir: Path) -> str:
    events = record_dir / "events.jsonl"
    if events.is_file():
        for line in events.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "c1_step_result":
                ins = (row.get("result") or {}).get("instruction") or ""
            elif row.get("event") == "c1_result":
                steps = row.get("step_results") or []
                ins = (steps[0] or {}).get("instruction") if steps else ""
            else:
                continue
            if ins in ("LOOK_LEFT", "LOOK_RIGHT"):
                return "LEFT" if ins == "LOOK_LEFT" else "RIGHT"
    timing = record_dir / "frames.csv"
    if timing.is_file():
        with timing.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                ins = (row.get("c1_instruction") or "").strip()
                if ins in ("LOOK_LEFT", "LOOK_RIGHT"):
                    return "LEFT" if ins == "LOOK_LEFT" else "RIGHT"
    return ""


def instruction_to_force(direction: str) -> str | None:
    d = direction.strip().upper()
    if d in ("LEFT", "RIGHT"):
        return d
    if d in ("LOOK_LEFT", "LOOK_RIGHT"):
        return "LEFT" if d == "LOOK_LEFT" else "RIGHT"
    return None


def dedup_frames(
    record_dir: Path,
    dest_root: Path,
    attempt_id: str,
) -> tuple[Path, int, int]:
    """Copy unique JPEGs into dest_root; return (frames_dir, kept, total)."""
    src_frames = record_dir / "frames"
    timing = record_dir / "frames.csv"
    if not src_frames.is_dir() or not timing.is_file():
        raise ValueError(f"Missing frames/ or frames.csv under {record_dir}")
    out_dir = dest_root / "dedup_frames" / attempt_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    with timing.open(encoding="utf-8-sig", newline="") as fh:
        rows_in = list(csv.DictReader(fh))
    # Neck-probe frames are recorded for the servo sweep only. Drop them so a
    # replay scores the same PAD/challenge frames, with their original timestamps.
    rows_in = [
        row for row in rows_in
        if (row.get("phase") or "").strip() != "NECK_PROBE"
    ]
    total = len(rows_in)
    kept_rows: list[dict[str, str]] = []
    last_bytes: bytes | None = None
    next_idx = 0
    for row in rows_in:
        idx = int(row["frame_idx"])
        src = src_frames / f"{idx:06d}.jpg"
        if not src.is_file():
            src = src_frames / f"{idx:06d}.jpeg"
        if not src.is_file():
            continue
        data = src.read_bytes()
        if last_bytes is not None and data == last_bytes:
            continue
        last_bytes = data
        dst = out_dir / f"{next_idx:06d}.jpg"
        dst.write_bytes(data)
        kept = dict(row)
        kept["frame_idx"] = str(next_idx)
        kept_rows.append(kept)
        next_idx += 1
    if not kept_rows:
        raise ValueError(f"No JPEG frames decoded under {src_frames}")
    fields = list(rows_in[0].keys()) if rows_in else kept_rows[0].keys()
    with (out_dir / "frames.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept_rows)
    return out_dir, len(kept_rows), total


PAD_BACKEND_OVERRIDE: str | None = None


def infer_pad_backend(meta: dict) -> str | None:
    if meta.get("pad_backend") in ("hypoc", "fasnet"):
        return str(meta["pad_backend"])
    method = str((meta.get("thresholds") or {}).get("method") or "")
    if method == "median_hypoc":
        return "hypoc"
    if method == "median_real":
        return "fasnet"
    return None


def runner_options(meta: dict) -> tuple[list[str], list[str]]:
    """Return (extra argv, notes about defaults)."""
    argv: list[str] = []
    notes: list[str] = []
    pad = PAD_BACKEND_OVERRIDE or infer_pad_backend(meta)
    if pad:
        argv.extend(["--pad-backend", pad])
    else:
        notes.append("pad_backend=select_pad_backend() default (hypoc unless VIGIL_PAD_BACKEND)")
    gallery = meta.get("live_enrollments_path") or meta.get("gallery_path")
    if gallery:
        argv.extend(["--live-enrollments-path", str(Path(str(gallery)).resolve())])
    else:
        notes.append(f"live gallery={DEFAULT_LIVE_ENROLLMENTS_PATH}")
    c1_steps = meta.get("c1_steps")
    if c1_steps in (1, 2, "1", "2"):
        argv.extend(["--c1-steps", str(int(c1_steps))])
    ib = identity_backend_from_meta(meta)
    if ib is not None:
        argv.extend(["--identity-backend", ib])
    else:
        argv.extend(["--identity-backend", normalize_identity_backend(None)])
        notes.append("identity_backend=arcface (default)")
    return argv, notes


def build_runner_command(
    *,
    attempt: AttemptRef,
    frames_dir: Path,
    log_dir: Path,
    scenario: str,
    attack_type: str,
    participant: str,
    audio: Path | None,
    extra_argv: list[str],
    disable_rules: str = "",
) -> list[str]:
    mode = str(attempt.meta.get("mode") or "passive")
    cmd = [
        sys.executable,
        "-B",
        str(RUNNER),
        "--camera",
        f"file:{frames_dir.resolve()}",
        "--mode",
        mode,
        "--shadow",
        "--no-tts",
        "--max-attempts",
        "1",
        "--attempt-log-dir",
        str(log_dir.resolve()),
        "--label",
        scenario,
        "--attack-type",
        validate_attack_type(attack_type),
        "--participant",
        participant,
    ]
    cmd.extend(extra_argv)
    if audio is not None and audio.is_file():
        cmd.extend(["--c2-audio-file", str(audio.resolve())])
    if str(disable_rules or "").strip():
        cmd.extend(["--disable-rules", str(disable_rules).strip()])
    return cmd


def parse_session_row(log_dir: Path) -> dict | None:
    rows = []
    for path in sorted(log_dir.glob("sessions_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != 1:
        return None
    return rows[0]


def replay_direction_from_session(row: dict) -> str:
    for step in row.get("c1_step_results") or []:
        ins = str(step.get("instruction") or "")
        if ins in ("LOOK_LEFT", "LOOK_RIGHT"):
            return "LEFT" if ins == "LOOK_LEFT" else "RIGHT"
    plan = row.get("challenge_plan")
    if isinstance(plan, list) and plan:
        ins = str(plan[0])
        if "LEFT" in ins:
            return "LEFT"
        if "RIGHT" in ins:
            return "RIGHT"
    return ""


def _fmt_optional_seconds(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def result_from_run(
    *,
    attempt: AttemptRef,
    repeat_idx: int,
    scenario: str,
    attack_type: str,
    participant: str,
    direction_original: str,
    frames_kept: int,
    frames_total: int,
    log_dir: Path,
    exit_code: int,
    run_seconds: float,
    error: str = "",
    c2_forced_sentence_id: str = "",
    lead_s: float | None = None,
    orig_asr_text: str = "",
    replay_asr_text: str = "",
    live_c2_fail_reason: str = "",
    replay_c2_fail_reason: str = "",
    live_final_decision: str = "",
) -> dict[str, str]:
    row = parse_session_row(log_dir)
    mode = str(attempt.meta.get("mode") or "")
    label = f"{scenario}/{attack_type}"
    replay_onset = replay_onset_s(row)
    replay_asr = replay_asr_text or str(row.get("c2_asr_text") or "") if row else replay_asr_text
    replay_c2_reason = replay_c2_fail_reason or str(row.get("c2_fail_reason") or "") if row else replay_c2_fail_reason
    voice_tail = {
        "c2_forced_sentence_id": c2_forced_sentence_id,
        "lead_s": _fmt_optional_seconds(lead_s),
        "orig_asr_text": orig_asr_text,
        "replay_asr_text": replay_asr,
        "replay_onset_s": _fmt_optional_seconds(replay_onset),
        "live_c2_fail_reason": live_c2_fail_reason,
        "replay_c2_fail_reason": replay_c2_reason,
        "live_final_decision": live_final_decision,
    }
    rule_tail = {col: "" for col in RULE_FAIL_COLUMNS + RULE_RAW_COLUMNS}
    if row is None:
        return {k: "" for k in RESULT_FIELDS} | {
            "attempt_id": attempt.attempt_id,
            "repeat_idx": str(repeat_idx),
            "day": attempt.day,
            "participant": participant,
            "scenario_label": scenario,
            "attack_type": attack_type,
            "label": label,
            "mode": mode,
            "direction_original": direction_original,
            "frames_kept": str(frames_kept),
            "frames_total": str(frames_total),
            "run_seconds": f"{run_seconds:.3f}",
            "exit_code": str(exit_code),
            "log_dir": str(log_dir),
            "error": error or f"session_rows_missing exit={exit_code}",
        } | voice_tail | rule_tail
    forced_logged = row.get("c2_forced_sentence_id")
    if forced_logged not in (None, "") and not c2_forced_sentence_id:
        c2_forced_sentence_id = str(forced_logged)
    return {
        "attempt_id": attempt.attempt_id,
        "repeat_idx": str(repeat_idx),
        "day": attempt.day,
        "participant": participant,
        "scenario_label": scenario,
        "attack_type": attack_type,
        "label": label,
        "mode": mode,
        "direction_replay": replay_direction_from_session(row),
        "direction_original": direction_original,
        "verdict_b2": str(row.get("verdict_b2") or ""),
        "verdict_b2_reason": str(row.get("verdict_b2_reason") or ""),
        "verdict_b3": str(row.get("verdict_b3") or ""),
        "verdict_b3_reason": str(row.get("verdict_b3_reason") or ""),
        "verdict_plus": str(row.get("verdict_plus") or ""),
        "verdict_plus_reason": str(row.get("verdict_plus_reason") or ""),
        "final_decision": str(row.get("final_decision") or ""),
        "plus_first_fail_reason": str(row.get("plus_first_fail_reason") or ""),
        "frames_kept": str(frames_kept),
        "frames_total": str(frames_total),
        "run_seconds": f"{run_seconds:.3f}",
        "exit_code": str(exit_code),
        "log_dir": str(log_dir),
        "error": error,
        "c2_forced_sentence_id": c2_forced_sentence_id or str(forced_logged or ""),
        "lead_s": _fmt_optional_seconds(lead_s),
        "orig_asr_text": orig_asr_text,
        "replay_asr_text": replay_asr,
        "replay_onset_s": _fmt_optional_seconds(replay_onset),
        "live_c2_fail_reason": live_c2_fail_reason,
        "replay_c2_fail_reason": replay_c2_reason,
        "live_final_decision": live_final_decision,
    } | {col: str(row.get(col) or "") for col in RULE_FAIL_COLUMNS + RULE_RAW_COLUMNS}


def read_results(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_results(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def resume_keys(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {(r["attempt_id"], r.get("repeat_idx", "0")) for r in rows}


def _is_genuine(attack_type: str) -> bool:
    return (attack_type or "none").lower() in ("", "none")


def _is_attack(attack_type: str) -> bool:
    low = (attack_type or "").lower()
    return low in PRESENTATION_ATTACKS or low == "unenrolled"


def _accepted(verdict: str) -> bool:
    return verdict == "ACCEPT"


def summary_rows(results: list[dict[str, str]]) -> list[dict[str, str]]:
    """Per label x system accepted/total plus pooled BPCER/APCER with Wilson CI."""
    by_label: dict[str, list[dict[str, str]]] = {}
    for row in results:
        if row.get("error"):
            continue
        by_label.setdefault(row["label"], []).append(row)

    def system_verdict(row: dict[str, str], system: str) -> str:
        mode = row.get("mode") or ""
        if system == "B2":
            return row["verdict_b2"] if mode == "random" else ""
        if system == "S2+":
            return row["verdict_plus"] if mode == "random" else ""
        if system == "B3":
            return row["verdict_b3"] if mode in VOICE_MODES else ""
        if system == "S3+":
            return row["verdict_plus"] if mode in VOICE_MODES else ""
        return ""

    out: list[dict[str, str]] = []
    systems = ("B2", "S2+", "B3", "S3+")

    def append_summary(
        *,
        label: str,
        system: str,
        scope: str,
        rows: list[dict[str, str]],
    ) -> None:
        usable = [r for r in rows if system_verdict(r, system)]
        if not usable:
            return
        accepted = sum(1 for r in usable if _accepted(system_verdict(r, system)))
        total = len(usable)
        rate, lo, hi = wilson_interval(accepted, total)
        out.append(
            {
                "label": label,
                "system": system,
                "scope": scope,
                "accepted": str(accepted),
                "total": str(total),
                "rate": "" if rate is None else f"{rate:.6f}",
                "wilson_lo": "" if lo is None else f"{lo:.6f}",
                "wilson_hi": "" if hi is None else f"{hi:.6f}",
            }
        )
        if scope != "all":
            return
        genuine = [r for r in usable if _is_genuine(r.get("attack_type", ""))]
        attacks = [r for r in usable if _is_attack(r.get("attack_type", ""))]
        if genuine:
            bf = sum(1 for r in genuine if not _accepted(system_verdict(r, system)))
            rate, lo, hi = wilson_interval(bf, len(genuine))
            out.append(
                {
                    "label": label,
                    "system": system,
                    "scope": "genuine_bpcer",
                    "accepted": str(bf),
                    "total": str(len(genuine)),
                    "rate": "" if rate is None else f"{rate:.6f}",
                    "wilson_lo": "" if lo is None else f"{lo:.6f}",
                    "wilson_hi": "" if hi is None else f"{hi:.6f}",
                }
            )
        if attacks:
            ak = sum(1 for r in attacks if _accepted(system_verdict(r, system)))
            rate, lo, hi = wilson_interval(ak, len(attacks))
            out.append(
                {
                    "label": label,
                    "system": system,
                    "scope": "attack_apcer",
                    "accepted": str(ak),
                    "total": str(len(attacks)),
                    "rate": "" if rate is None else f"{rate:.6f}",
                    "wilson_lo": "" if lo is None else f"{lo:.6f}",
                    "wilson_hi": "" if hi is None else f"{hi:.6f}",
                }
            )

    for label, group in sorted(by_label.items()):
        for system in systems:
            append_summary(label=label, system=system, scope="all", rows=group)

    pooled = [r for r in results if not r.get("error")]
    for system in systems:
        append_summary(label="__all__", system=system, scope="all", rows=pooled)

    return out


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ("label", "system", "scope", "accepted", "total", "rate", "wilson_lo", "wilson_hi")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records",
        nargs="+",
        type=Path,
        help="Record attempt folders and/or parent records/ directories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New or existing output directory (results.csv resume supported)",
    )
    parser.add_argument(
        "--mode-filter",
        choices=MODE_FILTERS,
        nargs="*",
        default=[],
        help="Keep attempts whose meta mode is listed (default: all modes)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Stop after N attempt runs (0=all)")
    parser.add_argument(
        "--only",
        dest="only_prefixes",
        nargs="*",
        default=[],
        help="Attempt id prefixes to include",
    )
    parser.add_argument(
        "--direction",
        choices=("recorded", "random"),
        default="random",
        help="recorded pins VIGIL_C1_FORCE from the original C1 issue",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Runs per attempt when --direction random (also applies to recorded)",
    )
    parser.add_argument("--timeout-s", type=float, default=240.0)
    parser.add_argument("--pad-backend", choices=("hypoc", "fasnet"), default="hypoc",
                        help="Force PAD backend for every replay (default hypoc = current S1)")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel runner processes (default 1). Frames are wall-clock paced: keep CPU unsaturated.",
    )
    parser.add_argument(
        "--disable-rules",
        default="",
        help="Forwarded to live_research_e2e_auth.py (--disable-rules T164,...)",
    )
    parser.add_argument(
        "--label-corrections",
        type=Path,
        nargs="+",
        default=[DEFAULT_CORRECTIONS, DEFAULT_CORRECTIONS.parent.parent / "robot_eval_20261207" / "label_corrections.txt"],
        help="label_corrections.txt (default: robot_eval_20261209)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List attempts and runner commands without executing",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.csv"
    existing = read_results(results_path)
    done = resume_keys(existing)
    corrections = {}
    for _lc in args.label_corrections or []:
        corrections.update(parse_label_corrections(Path(_lc).expanduser().resolve()))
    global PAD_BACKEND_OVERRIDE
    PAD_BACKEND_OVERRIDE = args.pad_backend
    mode_filter = set(args.mode_filter) if args.mode_filter else None
    attempts = collect_attempts(
        [p.expanduser().resolve() for p in args.records],
        mode_filter=mode_filter,
        only_prefixes=tuple(args.only_prefixes),
    )
    if not attempts:
        print("[REPLAY] no attempts matched", flush=True)
        return 2
    try:
        validate_correction_keys(attempts, corrections)
    except ValueError as exc:
        print(f"[REPLAY] {exc}", flush=True)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_root = out / f"runs_{stamp}"
    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)

    results = list(existing)
    ran = 0
    results_lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    futures = []

    def _record_row(row: dict, key: tuple) -> None:
        with results_lock:
            results.append(row)
            write_results(results_path, results)
            write_summary(out / "summary.csv", summary_rows(results))
            done.add(key)

    for attempt in attempts:
        scenario, attack_type, participant = corrected_labels(
            attempt.meta, attempt.attempt_id, corrections
        )
        direction_original = original_c1_direction(attempt.record_dir)
        force = (
            instruction_to_force(direction_original)
            if args.direction == "recorded"
            else None
        )
        extra_argv, notes = runner_options(attempt.meta)
        audio = attempt.record_dir / "audio.wav"
        mode = str(attempt.meta.get("mode") or "")
        c2_events = read_record_c2_events(attempt.record_dir)
        live_row = live_session_row(attempt.record_dir, attempt.meta)
        live_final = str((live_row or {}).get("final_decision") or "")
        orig_asr = str(c2_events.get("orig_asr_text") or "")
        live_c2_fail = str(c2_events.get("live_c2_fail_reason") or "")
        lead_s = OPEN_GUARD_S if mode in VOICE_MODES and audio.is_file() else 0.0
        forced_sentence = ""
        voice_errors = voice_replay_error_flags(
            mode=mode,
            has_audio=audio.is_file(),
            c2_events=c2_events,
            audio_path=audio if audio.is_file() else None,
            lead_s=lead_s,
        )
        sentence_id = c2_events.get("sentence_id")
        if mode in VOICE_MODES and sentence_id is not None:
            forced_sentence = str(sentence_id)
        if attempt.meta.get("mode") in VOICE_MODES and not audio.is_file():
            print(
                f"[WARN] {attempt.attempt_id}: voice mode without audio.wav",
                flush=True,
            )
        for repeat_idx in range(args.repeats):
            key = (attempt.attempt_id, str(repeat_idx))
            if key in done:
                print(f"[REPLAY] skip resume {attempt.attempt_id}#{repeat_idx}", flush=True)
                continue
            if args.limit and ran >= args.limit:
                break
            try:
                frames_dir, kept, total = dedup_frames(attempt.record_dir, out, attempt.attempt_id)
            except ValueError as exc:
                row_err = ";".join(voice_errors) if voice_errors else str(exc)
                results.append(
                    result_from_run(
                        attempt=attempt,
                        repeat_idx=repeat_idx,
                        scenario=scenario,
                        attack_type=attack_type,
                        participant=participant,
                        direction_original=direction_original,
                        frames_kept=0,
                        frames_total=0,
                        log_dir=out / "errors" / attempt.attempt_id,
                        exit_code=-2,
                        run_seconds=0.0,
                        error=row_err,
                        c2_forced_sentence_id=forced_sentence,
                        lead_s=lead_s,
                        orig_asr_text=orig_asr,
                        live_c2_fail_reason=live_c2_fail,
                        live_final_decision=live_final,
                    )
                )
                write_results(results_path, results)
                continue

            log_dir = run_root / f"{attempt.attempt_id}_{repeat_idx:02d}"
            log_dir.mkdir(parents=True, exist_ok=True)
            cmd = build_runner_command(
                attempt=attempt,
                frames_dir=frames_dir,
                log_dir=log_dir,
                scenario=scenario,
                attack_type=attack_type,
                participant=participant,
                audio=audio if audio.is_file() else None,
                extra_argv=extra_argv,
                disable_rules=str(getattr(args, "disable_rules", "") or ""),
            )
            (log_dir / "runner_cmd.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
            if notes:
                (log_dir / "runner_defaults.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
            print(
                f"[REPLAY] {attempt.attempt_id} mode={attempt.meta.get('mode')} "
                f"dedup={kept}/{total} -> {log_dir}",
                flush=True,
            )
            if args.dry_run:
                print("  " + " ".join(cmd), flush=True)
                continue

            env = os.environ.copy()
            if force:
                env["VIGIL_C1_FORCE"] = force
            else:
                env.pop("VIGIL_C1_FORCE", None)
            if mode in VOICE_MODES and forced_sentence:
                env["VIGIL_C2_FORCE_SENTENCE"] = forced_sentence
            else:
                env.pop("VIGIL_C2_FORCE_SENTENCE", None)
            if mode in VOICE_MODES and audio.is_file():
                env["VIGIL_C2_AUDIO_LEAD_S"] = str(OPEN_GUARD_S)
                env["VIGIL_C2_FILE_VAD"] = "robot"
            else:
                env.pop("VIGIL_C2_AUDIO_LEAD_S", None)
                env.pop("VIGIL_C2_FILE_VAD", None)
            # 12-11: hold the last frame inside recorder gaps (live TTS blocking)
            env.setdefault("VIGIL_FILE_FILL_GAP_S", "0.25")
            # 12-11: VIGIL_FILE_HOLD_END_S NOT set by default: a frozen last frame fakes
            # S2+ recenter wins on recordings that never contained a recenter phase.
            def _job(cmd=cmd, env=env, log_dir=log_dir, attempt=attempt, repeat_idx=repeat_idx,
                     scenario=scenario, attack_type=attack_type, participant=participant,
                     direction_original=direction_original, kept=kept, total=total,
                     voice_errors=voice_errors, forced_sentence=forced_sentence, lead_s=lead_s,
                     orig_asr=orig_asr, live_c2_fail=live_c2_fail, live_final=live_final, key=key):
                started = time.perf_counter()
                exit_code = 0
                error = ";".join(voice_errors)
                try:
                    with (log_dir / "runner_output.txt").open("w", encoding="utf-8") as fh:
                        proc = subprocess.run(
                            cmd,
                            cwd=Path(__file__).resolve().parent,
                            stdout=fh,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout_s,
                            check=False,
                            env=env,
                        )
                    exit_code = proc.returncode
                except subprocess.TimeoutExpired:
                    exit_code = -1
                    error = ";".join([*voice_errors, "runner_timeout"])
                run_seconds = time.perf_counter() - started
                row = result_from_run(
                    attempt=attempt,
                    repeat_idx=repeat_idx,
                    scenario=scenario,
                    attack_type=attack_type,
                    participant=participant,
                    direction_original=direction_original,
                    frames_kept=kept,
                    frames_total=total,
                    log_dir=log_dir,
                    exit_code=exit_code,
                    run_seconds=run_seconds,
                    error=error,
                    c2_forced_sentence_id=forced_sentence,
                    lead_s=lead_s,
                    orig_asr_text=orig_asr,
                    live_c2_fail_reason=live_c2_fail,
                    live_final_decision=live_final,
                )
                _record_row(row, key)

            if pool is not None:
                futures.append(pool.submit(_job))
            else:
                _job()
            ran += 1
        if args.limit and ran >= args.limit:
            break

    if pool is not None:
        for fut in futures:
            fut.result()
        pool.shutdown(wait=True)
    write_summary(out / "summary.csv", summary_rows(results))
    print(f"[REPLAY] wrote {results_path} ({len(results)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())