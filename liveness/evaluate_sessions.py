"""Aggregate session JSONL research logs into per-condition metrics."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

FINAL_ACCEPT = "ACCEPT"
FINAL_INCOMPLETE = "INCOMPLETE"

MODES_ORDER: tuple[str, ...] = ("passive", "random", "random_voice", "fixed", "challenge")
PRESENTATION_ATTACKS: tuple[str, ...] = (
    "print",
    "moving_print",
    "replay",
    "phone",
    "mask",
    "other",
    "photo_live_reader",
    "replay_voice",
    "head_turn_replay",
    "deepfake_screen",
)
# Genuine user deliberately doing the wrong thing; acceptance = control failure.
# Reported separately, never part of APCER/ACER.
CONTROL_TYPES: tuple[str, ...] = (
    "control_wrong_direction",
    "control_wrong_sentence",
    "control_other_reader",
    "control_replay_voice_live_face",
)
INJECTION_TYPES: tuple[str, ...] = (
    "inject_genuine_replay", "inject_deepfake", "inject_faceswap", "inject_lipsync",
)
ATTACK_UNENROLLED = "unenrolled"
BONA_FIDE_ATTACK = "none"

DEFAULT_GLOB = "attempt_logs/sessions_*.jsonl"
DEFAULT_OUT = "attempt_logs/eval_summary.csv"
Z_95 = 1.96


def wilson_interval(k: int, n: int, *, z: float = Z_95) -> tuple[float | None, float | None, float | None]:
    """Return (rate, lo, hi) for k successes in n trials; all None if n == 0."""
    if n <= 0:
        return None, None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt((p * (1.0 - p) / n) + z2 / (4.0 * n * n)) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return p, lo, hi


def _attack_type(row: dict[str, Any]) -> str:
    labels = row.get("labels") or {}
    if not isinstance(labels, dict):
        return BONA_FIDE_ATTACK
    at = labels.get("attack_type")
    if at is None or str(at).strip() == "":
        return BONA_FIDE_ATTACK
    return str(at).strip().lower()


def _participant(row: dict[str, Any]) -> str:
    labels = row.get("labels") or {}
    if isinstance(labels, dict):
        return str(labels.get("participant") or "")
    return ""


def _is_accept(row: dict[str, Any]) -> bool:
    return str(row.get("final_decision") or "") == FINAL_ACCEPT


def _is_incomplete(row: dict[str, Any]) -> bool:
    return str(row.get("final_decision") or "") == FINAL_INCOMPLETE


def _numeric_ms(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_session_rows(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    bad = 0
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"[WARN] cannot read {path}: {exc}", file=sys.stderr)
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                bad += 1
                print(f"[WARN] skip bad json {path}:{lineno}", file=sys.stderr)
                continue
            if not isinstance(obj, dict):
                bad += 1
                print(f"[WARN] skip non-object {path}:{lineno}", file=sys.stderr)
                continue
            rows.append(obj)
    return rows, bad


def filter_rows(
    rows: Iterable[dict[str, Any]],
    *,
    interaction_mode: str | None,
    participant: str | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if interaction_mode and str(row.get("interaction_mode") or "").lower() != interaction_mode.lower():
            continue
        if participant is not None and participant != "" and _participant(row) != participant:
            continue
        out.append(row)
    return out


def _rate_entry(k: int, n: int) -> dict[str, Any]:
    rate, lo, hi = wilson_interval(k, n)
    return {
        "numerator": k,
        "denominator": n,
        "rate": rate,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def compute_condition_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Metrics for one mode/condition."""
    all_n = len(rows)
    incomplete_n = sum(1 for r in rows if _is_incomplete(r))
    complete = [r for r in rows if not _is_incomplete(r)]

    counts: dict[str, int] = {
        BONA_FIDE_ATTACK: 0,
        ATTACK_UNENROLLED: 0,
        **{t: 0 for t in PRESENTATION_ATTACKS},
        **{t: 0 for t in CONTROL_TYPES},
        **{t: 0 for t in INJECTION_TYPES},
    }
    for r in complete:
        at = _attack_type(r)
        if at in counts:
            counts[at] += 1
        elif at != BONA_FIDE_ATTACK:
            counts["other"] = counts.get("other", 0) + 1

    apcer: dict[str, dict[str, Any]] = {}
    apcer_rates: list[float] = []
    apcer_best: dict[str, Any] | None = None
    for atk in PRESENTATION_ATTACKS:
        group = [r for r in complete if _attack_type(r) == atk]
        n = len(group)
        k = sum(1 for r in group if _is_accept(r))
        entry = _rate_entry(k, n)
        apcer[atk] = entry
        if n > 0 and entry["rate"] is not None:
            apcer_rates.append(entry["rate"])
            if apcer_best is None or entry["rate"] > apcer_best["rate"]:
                apcer_best = {"type": atk, **entry}

    apcer_max_rate: float | None = None
    apcer_max_lo: float | None = None
    apcer_max_hi: float | None = None
    apcer_max_type = ""
    if apcer_best is not None:
        apcer_max_rate = apcer_best["rate"]
        apcer_max_lo = apcer_best["ci_lo"]
        apcer_max_hi = apcer_best["ci_hi"]
        apcer_max_type = str(apcer_best["type"])

    bf = [r for r in complete if _attack_type(r) == BONA_FIDE_ATTACK]
    bf_n = len(bf)
    bf_accept = sum(1 for r in bf if _is_accept(r))
    bf_not_accept = bf_n - bf_accept
    bpcer = _rate_entry(bf_not_accept, bf_n)

    acer_rate: float | None = None
    acer_lo: float | None = None
    acer_hi: float | None = None
    if apcer_max_rate is not None and bpcer["rate"] is not None:
        acer_rate = (apcer_max_rate + bpcer["rate"]) / 2.0
        if apcer_max_lo is not None and bpcer["ci_lo"] is not None:
            acer_lo = (apcer_max_lo + bpcer["ci_lo"]) / 2.0
        if apcer_max_hi is not None and bpcer["ci_hi"] is not None:
            acer_hi = (apcer_max_hi + bpcer["ci_hi"]) / 2.0

    control_accept: dict[str, dict[str, Any]] = {}
    for ctl in CONTROL_TYPES:
        group = [r for r in complete if _attack_type(r) == ctl]
        control_accept[ctl] = _rate_entry(sum(1 for r in group if _is_accept(r)), len(group))

    injection_accept = {}
    for kind in INJECTION_TYPES:
        group = [r for r in complete if _attack_type(r) == kind]
        injection_accept[kind] = _rate_entry(sum(_is_accept(r) for r in group), len(group))

    unenrolled = [r for r in complete if _attack_type(r) == ATTACK_UNENROLLED]
    ue_n = len(unenrolled)
    ue_k = sum(1 for r in unenrolled if _is_accept(r))
    impostor = _rate_entry(ue_k, ue_n)

    attack_pool = [
        r
        for r in complete
        if _attack_type(r) in PRESENTATION_ATTACKS or _attack_type(r) == ATTACK_UNENROLLED
    ]
    e2e_k = sum(1 for r in attack_pool if _is_accept(r))
    e2e = _rate_entry(e2e_k, len(attack_pool))

    complete_n = len(complete)
    completion = _rate_entry(complete_n, all_n)

    reason_counts = Counter(str(r.get("reason") or "") for r in complete)
    c1_trigger_counts = Counter()
    for row in rows:
        triggers = row.get("c1_trigger_reasons")
        if isinstance(triggers, list):
            c1_trigger_counts.update({reason for reason in triggers if isinstance(reason, str)})

    def _collect_ms(key: str) -> list[float]:
        vals: list[float] = []
        for r in bf:
            v = _numeric_ms(r.get(key))
            if v is not None:
                vals.append(v)
        return vals

    total_ms_vals = _collect_ms("total_ms")
    ttd_vals = _collect_ms("time_to_decision_ms")
    c1_vals = _collect_ms("c1_ms")

    retries_vals = [int(r.get("retries") or 0) for r in bf]
    timeouts_vals = [int(r.get("timeouts") or 0) for r in bf]
    timeout_rows = sum(1 for r in bf if int(r.get("timeouts") or 0) > 0)
    timeout_rate = _rate_entry(timeout_rows, bf_n)

    def _mean(vals: Sequence[float | int]) -> float | None:
        if not vals:
            return None
        return sum(vals) / len(vals)

    def _median(vals: Sequence[float]) -> float | None:
        if not vals:
            return None
        return float(statistics.median(vals))

    c2 = [r for r in complete if r.get('c2_triggered') in (True, 1, 'true', 'True')]
    c2_timing_keys = sorted({key for r in c2 for key in (r.get('c2_timings_ms') or {})
                             if isinstance(r.get('c2_timings_ms'), dict)})
    c2_metrics = {
        'n_triggered': len(c2),
        'pass_rate': _rate_entry(sum(r.get('c2_passed') is True for r in c2), len(c2)),
        'fail_reason_counts': dict(Counter(str(r.get('c2_fail_reason') or 'passed') for r in c2)),
        'means': {key: _mean([v for r in c2 if (v := _numeric_ms(r.get(key))) is not None])
                  for key in ('c2_wer', 'c2_speaker_score', 'c2_speaker_best_other_score',
                              'c2_lipsync_score', 'c2_lipsync_lag_ms', 'c2_speech_ms',
                              'c2_pad_median', 'c2_l2_median', 'c2_ms')},
        'timing_ms_mean': {key: _mean([v for r in c2 if isinstance(r.get('c2_timings_ms'), dict)
                                     and (v := _numeric_ms(r['c2_timings_ms'].get(key))) is not None])
                           for key in c2_timing_keys},
    }

    return {
        "n_total": all_n,
        "n_incomplete": incomplete_n,
        "n_complete": complete_n,
        "counts": counts,
        "apcer": apcer,
        "control_accept": control_accept,
        "injection_accept_rate": injection_accept,
        "apcer_max": {
            "type": apcer_max_type,
            "rate": apcer_max_rate,
            "ci_lo": apcer_max_lo,
            "ci_hi": apcer_max_hi,
        },
        "bpcer": bpcer,
        "acer": {
            "rate": acer_rate,
            "ci_lo": acer_lo,
            "ci_hi": acer_hi,
        },
        "impostor_accept_rate": impostor,
        "e2e_attack_accept_rate": e2e,
        "completion_rate": completion,
        "reason_counts": dict(reason_counts),
        "c1_trigger_counts": dict(c1_trigger_counts),
        "c2": c2_metrics,
        "bona_fide_timing": {
            "total_ms_mean": _mean(total_ms_vals),
            "total_ms_median": _median(total_ms_vals),
            "time_to_decision_ms_mean": _mean(ttd_vals),
            "time_to_decision_ms_median": _median(ttd_vals),
            "c1_ms_mean": _mean(c1_vals),
            "c1_ms_median": _median(c1_vals),
            "retries_mean": _mean(retries_vals),
            "timeouts_mean": _mean(timeouts_vals),
            "timeout_session_rate": timeout_rate,
        },
    }


def _fmt_rate(entry: dict[str, Any]) -> str:
    if entry.get("denominator", 0) == 0 or entry.get("rate") is None:
        return ""
    r = entry["rate"]
    lo = entry.get("ci_lo")
    hi = entry.get("ci_hi")
    if lo is None or hi is None:
        return f"{r:.4f}"
    return f"{r:.4f} [{lo:.4f}, {hi:.4f}] (n={entry['denominator']})"


def _fmt_optional_float(v: float | None) -> str:
    if v is None:
        return ""
    return f"{v:.2f}"


def print_condition_table(mode: str, metrics: dict[str, Any]) -> None:
    print(f"\n=== mode: {mode} ===")
    print(f"rows: {metrics['n_total']}  incomplete: {metrics['n_incomplete']}  complete: {metrics['n_complete']}")
    print("counts (complete only):")
    for key in (BONA_FIDE_ATTACK, *PRESENTATION_ATTACKS, ATTACK_UNENROLLED):
        print(f"  {key}: {metrics['counts'].get(key, 0)}")
    print("Injection acceptance (excluded from APCER/ACER):")
    for kind in INJECTION_TYPES:
        print(f"  {kind}: {_fmt_rate(metrics['injection_accept_rate'][kind])}")
    print("APCER by attack type (presentation only; unenrolled excluded):")
    for atk in PRESENTATION_ATTACKS:
        print(f"  {atk}: {_fmt_rate(metrics['apcer'][atk])}")
    am = metrics["apcer_max"]
    if am["rate"] is not None:
        print(
            f"APCER_max ({am['type']}): {am['rate']:.4f} "
            f"[{am['ci_lo']:.4f}, {am['ci_hi']:.4f}]"
        )
    else:
        print("APCER_max:")
    print(f"BPCER: {_fmt_rate(metrics['bpcer'])}")
    acer = metrics["acer"]
    if acer["rate"] is not None:
        print(
            f"ACER: {acer['rate']:.4f} "
            f"[{acer['ci_lo']:.4f}, {acer['ci_hi']:.4f}]"
            if acer["ci_lo"] is not None
            else f"ACER: {acer['rate']:.4f}"
        )
    else:
        print("ACER:")
    print(f"impostor_accept_rate: {_fmt_rate(metrics['impostor_accept_rate'])}")
    print(f"e2e_attack_accept_rate: {_fmt_rate(metrics['e2e_attack_accept_rate'])}")
    print(f"completion_rate: {_fmt_rate(metrics['completion_rate'])}")
    print("bona fide timing (complete bona fide only):")
    bt = metrics["bona_fide_timing"]
    print(f"  total_ms mean/median: {_fmt_optional_float(bt['total_ms_mean'])} / {_fmt_optional_float(bt['total_ms_median'])}")
    print(
        f"  time_to_decision_ms mean/median: "
        f"{_fmt_optional_float(bt['time_to_decision_ms_mean'])} / {_fmt_optional_float(bt['time_to_decision_ms_median'])}"
    )
    print(f"  c1_ms mean/median: {_fmt_optional_float(bt['c1_ms_mean'])} / {_fmt_optional_float(bt['c1_ms_median'])}")
    print(f"  retries mean: {_fmt_optional_float(bt['retries_mean'])}")
    print(f"  timeouts mean: {_fmt_optional_float(bt['timeouts_mean'])}")
    print(f"  timeout_session_rate: {_fmt_rate(bt['timeout_session_rate'])}")
    if metrics["c1_trigger_counts"]:
        print("C1 trigger counts (all sessions):")
        for reason, count in sorted(metrics["c1_trigger_counts"].items()):
            print(f"  {reason!r}: {count}")
    if metrics["reason_counts"]:
        print("reason counts (complete):")
        for reason, cnt in sorted(metrics["reason_counts"].items(), key=lambda x: (-x[1], x[0])):
            print(f"  {reason!r}: {cnt}")


def metrics_to_csv_rows(mode: str, metrics: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add(metric: str, value: Any, *, subgroup: str = "", entry: dict[str, Any] | None = None) -> None:
        row: dict[str, str] = {
            "condition": mode,
            "metric": metric,
            "subgroup": subgroup,
            "value": "" if value is None else str(value),
            "ci_lo": "",
            "ci_hi": "",
            "numerator": "",
            "denominator": "",
        }
        if entry is not None:
            if entry.get("numerator") is not None:
                row["numerator"] = str(entry["numerator"])
            if entry.get("denominator") is not None:
                row["denominator"] = str(entry["denominator"])
            if entry.get("rate") is not None:
                row["value"] = f"{entry['rate']:.6f}"
            if entry.get("ci_lo") is not None:
                row["ci_lo"] = f"{entry['ci_lo']:.6f}"
            if entry.get("ci_hi") is not None:
                row["ci_hi"] = f"{entry['ci_hi']:.6f}"
        rows.append(row)

    add("n_total", metrics["n_total"])
    add("n_incomplete", metrics["n_incomplete"])
    add("n_complete", metrics["n_complete"])
    c2 = metrics.get('c2', {})
    add('c2_n_triggered', c2.get('n_triggered', 0))
    if c2:
        add('c2_pass_rate', None, entry=c2['pass_rate'])
        for key, value in c2['means'].items():
            add(key + '_mean', value)
        for key, value in c2['timing_ms_mean'].items():
            add('c2_timing_ms_mean', value, subgroup=key)
        for reason, count in c2['fail_reason_counts'].items():
            add('c2_fail_reason_count', count, subgroup=reason)
    for key in (BONA_FIDE_ATTACK, *PRESENTATION_ATTACKS, ATTACK_UNENROLLED, *CONTROL_TYPES, *INJECTION_TYPES):
        add("count", metrics["counts"].get(key, 0), subgroup=key)
    for kind in INJECTION_TYPES:
        add("injection_accept_rate", None, subgroup=kind, entry=metrics["injection_accept_rate"][kind])
    for ctl in CONTROL_TYPES:
        add("control_accept_rate", None, subgroup=ctl, entry=metrics["control_accept"][ctl])
    for atk in PRESENTATION_ATTACKS:
        add("apcer", None, subgroup=atk, entry=metrics["apcer"][atk])
    add(
        "apcer_max",
        metrics["apcer_max"]["rate"],
        subgroup=metrics["apcer_max"]["type"],
    )
    if metrics["apcer_max"]["ci_lo"] is not None:
        rows[-1]["ci_lo"] = f"{metrics['apcer_max']['ci_lo']:.6f}"
        rows[-1]["ci_hi"] = f"{metrics['apcer_max']['ci_hi']:.6f}"
    add("bpcer", None, entry=metrics["bpcer"])
    add("acer", metrics["acer"]["rate"])
    if metrics["acer"]["ci_lo"] is not None:
        rows[-1]["ci_lo"] = f"{metrics['acer']['ci_lo']:.6f}"
        rows[-1]["ci_hi"] = f"{metrics['acer']['ci_hi']:.6f}"
    add("impostor_accept_rate", None, entry=metrics["impostor_accept_rate"])
    add("e2e_attack_accept_rate", None, entry=metrics["e2e_attack_accept_rate"])
    add("completion_rate", None, entry=metrics["completion_rate"])
    bt = metrics["bona_fide_timing"]
    for name in (
        "total_ms_mean",
        "total_ms_median",
        "time_to_decision_ms_mean",
        "time_to_decision_ms_median",
        "c1_ms_mean",
        "c1_ms_median",
        "retries_mean",
        "timeouts_mean",
    ):
        add(name, bt[name])
    add("timeout_session_rate", None, entry=bt["timeout_session_rate"])
    for reason, cnt in sorted(metrics["reason_counts"].items()):
        add("reason_count", cnt, subgroup=reason)
    for reason, count in sorted(metrics["c1_trigger_counts"].items()):
        add("c1_trigger_count", count, subgroup=reason)
    return rows


def write_csv(path: Path, table_rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "condition",
        "metric",
        "subgroup",
        "value",
        "ci_lo",
        "ci_hi",
        "numerator",
        "denominator",
    )
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in table_rows:
            w.writerow(row)


def group_by_mode(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        mode = str(r.get("mode") or "unknown")
        groups.setdefault(mode, []).append(r)
    return groups


def ordered_modes(groups: dict[str, list[dict[str, Any]]]) -> list[str]:
    extra = sorted(m for m in groups if m not in MODES_ORDER)
    return [m for m in MODES_ORDER if m in groups] + extra


def evaluate(
    rows: Sequence[dict[str, Any]],
    *,
    out_path: Path | None,
    print_tables: bool = True,
) -> dict[str, dict[str, Any]]:
    groups = group_by_mode(rows)
    all_metrics: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, str]] = []
    for mode in ordered_modes(groups):
        metrics = compute_condition_metrics(groups[mode])
        all_metrics[mode] = metrics
        if print_tables:
            print_condition_table(mode, metrics)
        csv_rows.extend(metrics_to_csv_rows(mode, metrics))
    if out_path is not None:
        write_csv(out_path, csv_rows)
    return all_metrics


def resolve_input_paths(
    *,
    files: Sequence[str] | None,
    default_glob: str,
) -> list[Path]:
    if files:
        return [Path(f) for f in files]
    return [Path(p) for p in sorted(glob.glob(default_glob))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate session JSONL research logs.")
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Session JSONL files (default: glob attempt_logs/sessions_*.jsonl)",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"CSV summary path (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--interaction-mode",
        default=None,
        help="Filter rows by interaction_mode (generic|personalised)",
    )
    parser.add_argument(
        "--participant",
        default=None,
        help="Filter rows by labels.participant",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    paths = resolve_input_paths(files=args.files, default_glob=DEFAULT_GLOB)
    if not paths:
        print("[WARN] no session files found", file=sys.stderr)
    rows, _bad = load_session_rows(paths)
    rows = filter_rows(
        rows,
        interaction_mode=args.interaction_mode,
        participant=args.participant,
    )
    evaluate(rows, out_path=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
