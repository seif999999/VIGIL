"""Evaluate frozen passive PAD over full Zalo 2022 training videos."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import cv2

from analyze_fasnet_temporal_aggregation import (
    _decide_from_real_mass,
    frame_exclusion_reason,
)
from evaluate_sessions import wilson_interval
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    FROZEN_PAD_WINDOW_S,
    eval_from_observation,
)

FrameScorer = Callable[[Any], tuple[str, bool, float | None, float | None,
                                    str | None, str | None, str]]
DECISIONS = ("REAL", "SPOOF", "UNCERTAIN", "NO_FACE")
LEGACY_CSV_FIELDS = ("fname", "label", "n_frames", "n_face_frames", "median_real",
                     "decision", "outcome")
CSV_FIELDS = (*LEGACY_CSV_FIELDS, "seconds", "processing_seconds", "error")
LIVENESS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = LIVENESS_DIR / "data" / "public_datasets" / "Zalo2022" / "raw"


@dataclass(frozen=True)
class VideoResult:
    fname: str
    label: int
    n_frames: int
    n_face_frames: int
    median_real: float | None
    decision: str
    seconds: float | None
    processing_seconds: float | None = None
    error: str | None = None

    @property
    def outcome(self) -> str:
        if self.label == 0:
            return "FN" if self.decision == "REAL" else "TP"
        return "TN" if self.decision == "REAL" else "FP"


class VideoDecodeError(ValueError):
    pass


def score_video(path: Path, label: int, score_frame: FrameScorer) -> VideoResult:
    capture = cv2.VideoCapture(str(path))
    n_frames = n_face_frames = 0
    real_scores: list[float] = []
    spoof_scores: list[float] = []
    try:
        if not capture.isOpened():
            raise VideoDecodeError(f"Cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        while True:
            try:
                ok, frame = capture.read()
            except cv2.error as exc:
                raise VideoDecodeError(f"Cannot decode {path}: {exc}") from exc
            if not ok:
                break
            n_frames += 1
            face, _, real, spoof, native, error, _ = score_frame(frame)
            n_face_frames += face != "NO_FACE"
            observation = eval_from_observation(
                face_decision=face,
                fasnet_native_class=native,
                fasnet_real_score_avg=real,
                fasnet_spoof_score_combined=spoof,
                fasnet_error=error,
            )
            if frame_exclusion_reason(observation) or real is None or not isfinite(real):
                continue
            real_scores.append(real)
            if spoof is not None and isfinite(spoof):
                spoof_scores.append(spoof)
    finally:
        capture.release()

    if not n_frames:
        raise VideoDecodeError(f"Video has no decodable frames: {path}")
    if isfinite(frame_count) and frame_count > n_frames:
        raise VideoDecodeError(f"Decoded {n_frames} of {frame_count:g} reported frames: {path}")

    seconds = n_frames / fps if isfinite(fps) and fps > 0 else None
    median_real = median(real_scores) if real_scores else None
    if median_real is None:
        decision = "UNCERTAIN" if n_face_frames else "NO_FACE"
    else:
        decision = _decide_from_real_mass(
            median_real, median(spoof_scores) if spoof_scores else None,
            AUTH_PAD_REAL_MIN, FROZEN_PAD_SPOOF_MIN,
        )
    return VideoResult(path.name, label, n_frames, n_face_frames, median_real,
                       decision, seconds)


def make_scorer() -> FrameScorer:
    from eval_celeba_spoof_pad import LiveCelebaPadScorer, score_frame_pad

    models = LiveCelebaPadScorer()

    def score(frame: Any) -> tuple[str, bool, float | None, float | None,
                                  str | None, str | None, str]:
        return score_frame_pad(frame, detector=models.detector, fasnet=models.fasnet)

    return score


def _rate(errors: int, total: int) -> dict[str, Any]:
    rate, lo, hi = wilson_interval(errors, total)
    return {"numerator": errors, "denominator": total, "rate": rate,
            "wilson_95_ci": [lo, hi] if rate is not None else None}


def _metrics(rows: Sequence[VideoResult]) -> dict[str, Any]:
    outcomes = Counter(row.outcome for row in rows)
    decisions = Counter(row.decision for row in rows)
    apcer = _rate(outcomes["FN"], outcomes["TP"] + outcomes["FN"])
    bpcer = _rate(outcomes["FP"], outcomes["TN"] + outcomes["FP"])
    acer = None
    acer_ci = None
    if apcer["rate"] is not None and bpcer["rate"] is not None:
        acer = (apcer["rate"] + bpcer["rate"]) / 2
        # ACER is an average of two proportions. Recover its variance from
        # the Wilson limits for the two independent label groups (MOVER).
        lower, upper = (
            sqrt(sum((rate["rate"] - rate["wilson_95_ci"][side]) ** 2
                     for rate in (apcer, bpcer))) / 2
            for side in (0, 1)
        )
        acer_ci = [max(0.0, acer - lower), min(1.0, acer + upper)]
    return {
        "n_videos": len(rows),
        "confusion": {key: outcomes[key] for key in ("TP", "FN", "TN", "FP")},
        "decisions": {key: decisions[key] for key in DECISIONS},
        "confusion_rates": {
            key: _rate(outcomes[key], outcomes[key] + outcomes[other])
            for key, other in (("TP", "FN"), ("FN", "TP"), ("TN", "FP"), ("FP", "TN"))
        },
        "apcer": apcer, "bpcer": bpcer, "acer": acer, "acer_wilson_mover_95_ci": acer_ci,
    }


def _distribution(values: Sequence[int | float]) -> dict[str, Any]:
    return {"n": len(values), "min": min(values, default=None),
            "median": median(values) if values else None,
            "max": max(values, default=None)}


def build_summary(rows: Sequence[VideoResult]) -> dict[str, Any]:
    by_label = {label: [row for row in rows if row.label == label] for label in (0, 1)}
    cascade = {}
    quantiles = {}
    for label, group in by_label.items():
        name = "attack" if label == 0 else "genuine"
        counts = Counter(row.decision for row in group)
        cascade[name] = {decision: counts[decision] for decision in DECISIONS}
        scores = sorted(row.median_real for row in group if row.median_real is not None)
        quantiles[name] = {"n": len(scores), **{
            f"p{p:02}": _quantile(scores, p) for p in (5, 25, 50, 75, 95)
        }}
    sweep = []
    for threshold in (0.95, 0.97, AUTH_PAD_REAL_MIN, 0.995):
        counts = {
            label: sum(row.median_real is not None and row.median_real >= threshold
                       for row in group)
            for label, group in by_label.items()
        }
        sweep.append({
            "real_min": threshold,
            "apcer": _rate(counts[0], len(by_label[0])),
            "bpcer": _rate(len(by_label[1]) - counts[1], len(by_label[1])),
        })
    return {
        "dataset": "Zalo AI Challenge 2022 Liveness (labeled train split)",
        "method": (
            f"One video per attempt. Score every frame and use the whole clip "
            f"(1–5 s, potentially shorter than the {FROZEN_PAD_WINDOW_S:g} s live "
            "window). Apply the frozen score thresholds to median usable FasNet "
            "scores without a minimum frame count. Only a single detected face "
            "can contribute a score. NO_FACE means no face was detected in any "
            "frame. Only REAL is accepted. Attack types are unavailable, so "
            "APCER is reported overall."
        ),
        "thresholds": {"real_min": AUTH_PAD_REAL_MIN, "spoof_min": FROZEN_PAD_SPOOF_MIN},
        "frames_per_video": _distribution([row.n_frames for row in rows]),
        "seconds_per_video": _distribution(
            [row.seconds for row in rows if row.seconds is not None]
        ),
        "missing_video_durations": sum(row.seconds is None for row in rows),
        "with_no_face": _metrics(rows),
        "without_no_face": _metrics([row for row in rows if row.decision != "NO_FACE"]),
        "cascade_by_label": cascade,
        "cascade_note": (
            "PAD-only view. REAL is outright PAD acceptance, SPOOF is an outright PAD "
            "rejection, and UNCERTAIN is eligible for C1 in S2/S3 when identity permits. "
            "Decisions for identity and C1 were not measured."
        ),
        "median_real_quantiles": quantiles,
        "real_threshold_sensitivity_with_no_face": sweep,
        "total_frames": sum(row.n_frames for row in rows),
        "runtime_seconds": sum(row.processing_seconds or 0 for row in rows),
        "missing_runtime_rows": sum(row.processing_seconds is None for row in rows),
        "unreadable_videos": {row.fname: row.error for row in rows if row.error},
        "accepted_attack_filenames": [row.fname for row in rows if row.outcome == "FN"],
    }


def _quantile(scores: Sequence[float], percent: int) -> float | None:
    if not scores:
        return None
    index, fraction = divmod((len(scores) - 1) * percent, 100)
    return scores[index] + (scores[min(index + 1, len(scores) - 1)] - scores[index]) * fraction / 100


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _duration(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _format_rate(entry: dict[str, Any]) -> str:
    ci = entry["wilson_95_ci"]
    return (f"{_percent(entry['rate'])} [{_percent(ci[0])}, {_percent(ci[1])}]"
            if ci is not None else "n/a")


def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        summary["dataset"], summary["method"], "",
        "Sample | Videos | TP | FN | TN | FP | REAL | SPOOF | UNCERTAIN | "
        "NO_FACE | APCER [Wilson 95% CI] | BPCER [Wilson 95% CI] | ACER [Wilson MOVER 95% CI]",
    ]
    for title, key in (("With NO_FACE", "with_no_face"),
                       ("Without NO_FACE", "without_no_face")):
        block = summary[key]
        cells = [title, block["n_videos"], *block["confusion"].values(),
                 *block["decisions"].values(), _format_rate(block["apcer"]),
                 _format_rate(block["bpcer"]), _format_rate({
                     "rate": block["acer"], "wilson_95_ci": block["acer_wilson_mover_95_ci"]
                 })]
        lines.append(" | ".join(map(str, cells)))
        lines.append("  Within-label proportions and Wilson 95% CIs: " + "; ".join(
            f"{name} {_format_rate(rate)}" for name, rate in block["confusion_rates"].items()
        ))
    lines.append("")
    for title, key in (("Frames per video", "frames_per_video"),
                       ("Seconds per video", "seconds_per_video")):
        stats = summary[key]
        values = [f"{stats[k]:.3g}" if stats[k] is not None else "n/a"
                  for k in ("min", "median", "max")]
        lines.append(f"{title} (min / median / max, n={stats['n']}): "
                     + " / ".join(values))
    if summary["missing_video_durations"]:
        lines.append(f"Unknown durations: {summary['missing_video_durations']}")
    lines.extend([
        f"Total frames: {summary['total_frames']}",
        f"Active evaluation runtime: {_duration(summary['runtime_seconds'])} "
        f"(missing timing on {summary['missing_runtime_rows']} rows)",
        f"Unreadable videos: {len(summary['unreadable_videos'])} "
        "(included as not accepted, recorded separately from NO_FACE)",
    ])
    for fname, error in summary["unreadable_videos"].items():
        lines.append(f"  {fname}: {error}")
    lines.extend(["", summary["cascade_note"], "Label | REAL | SPOOF | UNCERTAIN | NO_FACE"])
    for name, counts in summary["cascade_by_label"].items():
        lines.append(" | ".join(map(str, (name, *counts.values()))))
    lines.extend(["", "Median REAL score | n | p05 | p25 | p50 | p75 | p95"])
    for name, values in summary["median_real_quantiles"].items():
        cells = [name, str(values["n"])]
        cells.extend("n/a" if value is None else f"{value:.6f}"
                     for key, value in values.items() if key != "n")
        lines.append(" | ".join(cells))
    lines.extend(["", "Threshold sensitivity, including NO_FACE | APCER | BPCER"])
    for point in summary["real_threshold_sensitivity_with_no_face"]:
        lines.append(f"{point['real_min']:g} | {_format_rate(point['apcer'])} | "
                     f"{_format_rate(point['bpcer'])}")
    lines.extend(["", "Accepted attacks: " + (", ".join(summary["accepted_attack_filenames"]) or "none")])
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: Path, rows: Sequence[VideoResult]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_video.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in CSV_FIELDS})
    return write_summary(out_dir, rows)


def write_summary(out_dir: Path, rows: Sequence[VideoResult]) -> str:
    summary = build_summary(rows)
    summary_text = format_summary(summary)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    return summary_text


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Zalo raw directory containing train/train/label.csv.")
    parser.add_argument("--limit", type=int, help="Process at most N labeled videos.")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out-dir", type=Path,
                        help="Defaults to attempt_logs/zalo_eval_<timestamp>.")
    output.add_argument("--resume", type=Path, metavar="OUT_DIR",
                        help="Append missing videos to this existing evaluation.")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def default_out_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return LIVENESS_DIR / "attempt_logs" / f"zalo_eval_{stamp}"


def load_entries(data_root: Path, limit: int | None = None) -> list[tuple[Path, int]]:
    train = data_root / "train" / "train"
    label_file = train / "label.csv"
    entries: list[tuple[Path, int]] = []
    seen: set[str] = set()
    with label_file.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["fname", "liveness_score"]:
            raise ValueError(f"Unexpected header in {label_file}: {reader.fieldnames!r}")
        for row in reader:
            fname, label = row["fname"], row["liveness_score"]
            if (
                None in row or not fname or Path(fname).name != fname
                or any(char in fname for char in "/\\:")
                or Path(fname).suffix.lower() != ".mp4"
                or label not in {"0", "1"}
            ):
                raise ValueError(f"Invalid name or label in {label_file}, line {reader.line_num}")
            key = fname.casefold()
            if key in seen:
                raise ValueError(f"Duplicate filename in {label_file}: {fname}")
            seen.add(key)
            entries.append((train / "videos" / fname, int(label)))
    if not entries:
        raise ValueError(f"No labels in {label_file}")
    selected = entries[:limit]
    for path, _ in selected:
        if not path.is_file():
            raise FileNotFoundError(f"Labeled video is missing: {path}")
    return selected


def _csv_row(row: VideoResult) -> dict[str, Any]:
    return {field: getattr(row, field) for field in CSV_FIELDS}


def _optional_float(value: str | None) -> float | None:
    if value in ("", None):
        return None
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError(f"Invalid numeric value: {value!r}")
    return result


def read_checkpoint(csv_path: Path, expected: dict[str, int], *, repair_tail: bool = False
                    ) -> tuple[dict[str, VideoResult], bool]:
    if repair_tail:
        # A process killed during a write may leave an unterminated last row.
        # This evaluator always writes each complete row with a line terminator.
        with csv_path.open("r+b") as file:
            data = file.read()
            if data and not data.endswith(b"\n"):
                end = data.rfind(b"\n") + 1
                if not end:
                    raise ValueError(f"Missing complete CSV header in {csv_path}")
                file.truncate(end)
                print(f"Discarded incomplete trailing record in {csv_path}", flush=True)
    rows: dict[str, VideoResult] = {}
    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = tuple(reader.fieldnames or ())
        legacy = fields == LEGACY_CSV_FIELDS
        if fields != CSV_FIELDS and not legacy:
            raise ValueError(f"Unexpected checkpoint header in {csv_path}: {fields!r}")
        for raw in reader:
            fname = raw["fname"]
            try:
                if None in raw or None in raw.values():
                    raise ValueError("Incomplete CSV row")
                if fname in rows:
                    raise ValueError(f"Duplicate video {fname}")
                label = int(raw["label"])
                if fname not in expected or expected[fname] != label:
                    raise ValueError(f"Unexpected filename or label for {fname}")
                row = VideoResult(
                    fname, label, int(raw["n_frames"]), int(raw["n_face_frames"]),
                    _optional_float(raw["median_real"]), raw["decision"],
                    _optional_float(raw.get("seconds")), _optional_float(raw.get("processing_seconds")),
                    raw.get("error") or None,
                )
                if (
                    not 0 <= row.n_face_frames <= row.n_frames
                    or row.outcome != raw["outcome"]
                    or (row.decision not in DECISIONS and row.decision != "UNREADABLE")
                    or bool(row.error) != (row.decision == "UNREADABLE")
                ):
                    raise ValueError(f"Inconsistent checkpoint row for {fname}")
            except ValueError as exc:
                raise ValueError(f"{csv_path}, line {reader.line_num}: {exc}") from exc
            rows[fname] = row
    return rows, legacy


def run_evaluation(entries: Sequence[tuple[Path, int]], out_dir: Path,
                   score_frame: FrameScorer | None = None, *, resume: bool = False) -> str:
    expected = {path.name: label for path, label in entries}
    csv_path = out_dir / "per_video.csv"
    rows = {}
    if resume:
        rows, legacy = read_checkpoint(csv_path, expected, repair_tail=True)
        if legacy:
            upgraded = csv_path.with_suffix(".upgrade")
            with upgraded.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(_csv_row(row) for row in rows.values())
            upgraded.replace(csv_path)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    initial_count = len(rows)
    print(f"Starting at {initial_count}/{len(entries)} completed videos", flush=True)
    start = perf_counter()
    prior_seconds = sum(row.processing_seconds or 0 for row in rows.values())
    with csv_path.open("a" if resume else "x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not resume:
            writer.writeheader()
            file.flush()
        last_checkpoint = start
        for path, label in entries:
            if path.name in rows:
                continue
            if score_frame is None:
                score_frame = make_scorer()
            try:
                row = score_video(path, label, score_frame)
            except VideoDecodeError as exc:
                error = " ".join(str(exc).splitlines())
                print(f"Unreadable video {path.name}: {error}", flush=True)
                row = VideoResult(path.name, label, 0, 0, None, "UNREADABLE", None, error=error)
            now = perf_counter()
            row = replace(row, processing_seconds=now - last_checkpoint)
            writer.writerow(_csv_row(row))
            file.flush()
            last_checkpoint = now
            rows[path.name] = row
            count = len(rows)
            if count % 25 == 0 or count == len(entries):
                elapsed = now - start
                eta = elapsed / (count - initial_count) * (len(entries) - count)
                print(f"Scored {count}/{len(entries)} videos | "
                      f"elapsed {_duration(prior_seconds + elapsed)} | ETA {_duration(eta)}",
                      flush=True)
    saved, _ = read_checkpoint(csv_path, expected)
    if saved.keys() != expected.keys():
        raise ValueError(f"Checkpoint contains {len(saved)} of {len(expected)} expected videos")
    return write_summary(out_dir, [saved[path.name] for path, _ in entries])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.resume or args.out_dir or default_out_dir()
    entries = load_entries(args.data_root, args.limit)
    print(f"Scoring {len(entries)} labeled training videos from {args.data_root}", flush=True)
    print(run_evaluation(entries, out_dir, resume=args.resume is not None), end="")
    print(f"Wrote outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
