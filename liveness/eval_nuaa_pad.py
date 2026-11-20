"""Evaluate frozen PASSIVE PAD on the public NUAA still-image dataset.

Uses the same SCRFD + FasNet path as live (FriendAuthPipeline perception) and
the frozen median_real window rule from research_e2e_pad.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

import cv2

from analyze_fasnet_temporal_aggregation import (
    WindowDecision,
    _decide_from_real_mass,
    decide_median_real,
)
from evaluate_sessions import wilson_interval
from fasnet_liveness import FasNetClass, FasNetLiveness
from live_research_e2e_auth import create_scrfd_detector
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_METHOD,
    FROZEN_PAD_MIN_VALID,
    FROZEN_PAD_SPOOF_MIN,
    FROZEN_PAD_WINDOW_S,
    eval_from_observation,
)

NUAA_ROOT = Path(__file__).resolve().parent / "data" / "public_datasets" / "NUAA" / "raw"
SPLIT_INDEX = {
    "test": ("client_test_raw.txt", "imposter_test_raw.txt"),
    "train": ("client_train_raw.txt", "imposter_train_raw.txt"),
}

GroundClass = Literal["bona_fide", "attack"]
ImagePadClass = Literal["REAL", "SPOOF", "UNCERTAIN", "NO_FACE"]
RecordingPadClass = Literal["REAL", "SPOOF", "UNCERTAIN", "NO_FACE", "NO_DECISION"]


@dataclass(frozen=True)
class NuaaIndexEntry:
    rel_path: str
    ground_class: GroundClass
    line_no: int


@dataclass(frozen=True)
class NuaaFilenameMeta:
    stem: str
    subject_id: str
    glasses: str
    pos: str
    session: str
    pic_no: int
    recording_key: str


@dataclass
class ImageScoreResult:
    rel_path: str
    ground_class: GroundClass
    subject_id: str
    glasses: str
    pos: str
    session: str
    pic_no: int
    recording_key: str
    face_decision: str
    face_found: bool
    real_score: float | None
    spoof_score: float | None
    fasnet_native_class: str | None
    fasnet_error: str | None
    image_pad_class: ImagePadClass
    eval_row: dict[str, Any]


@dataclass
class RecordingAggregate:
    recording_key: str
    ground_class: GroundClass
    subject_id: str
    glasses: str
    pos: str
    session: str
    n_images: int
    n_valid: int
    median_real: float | None
    pad_class: RecordingPadClass
    accepted: bool
    window_state: str
    exclusions: dict[str, int]


class ImageScorer(Protocol):
    def score_entry(self, image_path: Path, entry: NuaaIndexEntry) -> ImageScoreResult: ...


def parse_nuaa_stem(stem: str) -> NuaaFilenameMeta:
    parts = stem.split("_")
    if len(parts) != 5:
        raise ValueError(f"expected 5 underscore fields in {stem!r}")
    pic_no = int(parts[4])
    recording_key = "_".join(parts[:4])
    return NuaaFilenameMeta(
        stem=stem,
        subject_id=parts[0],
        glasses=parts[1],
        pos=parts[2],
        session=parts[3],
        pic_no=pic_no,
        recording_key=recording_key,
    )


def load_nuaa_index(
    root: Path,
    *,
    split: str,
    limit: int | None = None,
) -> list[NuaaIndexEntry]:
    if split not in SPLIT_INDEX:
        raise ValueError(f"unknown split {split!r}")
    client_name, imposter_name = SPLIT_INDEX[split]
    entries: list[NuaaIndexEntry] = []
    for index_name, ground in (
        (client_name, "bona_fide"),
        (imposter_name, "attack"),
    ):
        index_path = root / index_name
        text = index_path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            rel = line.strip().replace("\\", "/")
            if not rel:
                continue
            entries.append(
                NuaaIndexEntry(rel_path=rel, ground_class=ground, line_no=line_no)
            )
            if limit is not None and len(entries) >= limit:
                return entries
    return entries


def resolve_image_path(root: Path, rel_path: str, *, ground_class: GroundClass) -> Path:
    base = "ClientRaw" if ground_class == "bona_fide" else "ImposterRaw"
    return root / base / Path(rel_path.replace("\\", "/"))


def per_image_pad_class(
    *,
    face_decision: str,
    real_score: float | None,
    spoof_score: float | None,
    fasnet_error: str | None,
) -> ImagePadClass:
    if face_decision != "FACE_OK":
        return "NO_FACE"
    if fasnet_error or real_score is None:
        return "UNCERTAIN"
    state = _decide_from_real_mass(
        float(real_score),
        float(spoof_score) if spoof_score is not None else None,
        AUTH_PAD_REAL_MIN,
        FROZEN_PAD_SPOOF_MIN,
    )
    return state  # type: ignore[return-value]


def recording_pad_class(decision: WindowDecision) -> RecordingPadClass:
    state = decision.state
    if state == "REAL":
        return "REAL"
    if state == "SPOOF":
        return "SPOOF"
    if state == "UNCERTAIN":
        return "UNCERTAIN"
    if state in ("INVALID", "ERROR"):
        ex = decision.exclusions
        n = decision.n_frames
        if (
            decision.n_valid == 0
            and n > 0
            and len(ex) == 1
            and ex.get("NO_FACE", 0) == n
        ):
            return "NO_FACE"
        return "NO_DECISION"
    return "NO_DECISION"


def aggregate_recording(
    images: Sequence[ImageScoreResult],
    *,
    recording_key: str,
) -> RecordingAggregate:
    if not images:
        raise ValueError("empty recording")
    meta = images[0]
    frames = [img.eval_row for img in images]
    decision = decide_median_real(
        list(frames),
        AUTH_PAD_REAL_MIN,
        FROZEN_PAD_SPOOF_MIN,
        window_s=FROZEN_PAD_WINDOW_S,
        min_valid=FROZEN_PAD_MIN_VALID,
        exclude_identity_failures=False,
    )
    pad_class = recording_pad_class(decision)
    return RecordingAggregate(
        recording_key=recording_key,
        ground_class=meta.ground_class,
        subject_id=meta.subject_id,
        glasses=meta.glasses,
        pos=meta.pos,
        session=meta.session,
        n_images=len(images),
        n_valid=decision.n_valid,
        median_real=decision.median_real,
        pad_class=pad_class,
        accepted=pad_class == "REAL",
        window_state=decision.state,
        exclusions=dict(decision.exclusions),
    )


def group_entries_by_recording(
    scored: Sequence[ImageScoreResult],
) -> list[tuple[str, list[ImageScoreResult]]]:
    order: list[str] = []
    buckets: dict[str, list[ImageScoreResult]] = defaultdict(list)
    for row in scored:
        key = row.recording_key
        if key not in buckets:
            order.append(key)
        buckets[key].append(row)
    return [(key, buckets[key]) for key in order]


def confusion_from_labels(
    *,
    ground_attack: Sequence[bool],
    accepted: Sequence[bool],
) -> dict[str, int]:
    if len(ground_attack) != len(accepted):
        raise ValueError("length mismatch")
    tp = fn = tn = fp = 0
    for is_attack, is_accepted in zip(ground_attack, accepted, strict=True):
        if is_attack:
            if is_accepted:
                fn += 1
            else:
                tp += 1
        else:
            if is_accepted:
                tn += 1
            else:
                fp += 1
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def _rate_entry(k: int, n: int) -> dict[str, Any]:
    rate, lo, hi = wilson_interval(k, n)
    return {
        "numerator": k,
        "denominator": n,
        "rate": rate,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def pad_error_rates(
    *,
    ground_attack: Sequence[bool],
    accepted: Sequence[bool],
) -> dict[str, Any]:
    cm = confusion_from_labels(ground_attack=ground_attack, accepted=accepted)
    n_attack = cm["TP"] + cm["FN"]
    n_bf = cm["TN"] + cm["FP"]
    apcer = _rate_entry(cm["FN"], n_attack)
    # BPCER: bona fide not accepted / bona fide = FP / n_bf
    bpcer = _rate_entry(cm["FP"], n_bf)
    acer_rate: float | None = None
    acer_lo: float | None = None
    acer_hi: float | None = None
    if apcer["rate"] is not None and bpcer["rate"] is not None:
        acer_rate = (apcer["rate"] + bpcer["rate"]) / 2.0
        if apcer["ci_lo"] is not None and bpcer["ci_lo"] is not None:
            acer_lo = (apcer["ci_lo"] + bpcer["ci_lo"]) / 2.0
        if apcer["ci_hi"] is not None and bpcer["ci_hi"] is not None:
            acer_hi = (apcer["ci_hi"] + bpcer["ci_hi"]) / 2.0
    return {
        "confusion": cm,
        "apcer_print": apcer,
        "bpcer": bpcer,
        "acer": {
            "rate": acer_rate,
            "ci_lo": acer_lo,
            "ci_hi": acer_hi,
            "components": {"apcer_print": apcer, "bpcer": bpcer},
        },
    }


def _outcome_counts(rows: Sequence[Any], attr: str) -> dict[str, int]:
    c: Counter[str] = Counter()
    for row in rows:
        c[str(getattr(row, attr))] += 1
    return dict(c)


def _breakdown_by_field(
    rows: Sequence[RecordingAggregate],
    field: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[RecordingAggregate]] = defaultdict(list)
    for row in rows:
        groups[str(getattr(row, field))].append(row)
    out: dict[str, dict[str, Any]] = {}
    for key, grp in sorted(groups.items()):
        out[key] = {
            "n_recordings": len(grp),
            "outcome_counts": _outcome_counts(grp, "pad_class"),
            "accepted": sum(1 for r in grp if r.accepted),
        }
    return out


def build_summary(
    *,
    split: str,
    image_rows: Sequence[ImageScoreResult],
    recording_rows: Sequence[RecordingAggregate],
    elapsed_s: float,
) -> dict[str, Any]:
    rec_attack = [r.ground_class == "attack" for r in recording_rows]
    rec_accepted = [r.accepted for r in recording_rows]
    img_attack = [r.ground_class == "attack" for r in image_rows]
    img_accepted = [r.image_pad_class == "REAL" for r in image_rows]

    bf_rec = [r for r in recording_rows if r.ground_class == "bona_fide"]
    atk_rec = [r for r in recording_rows if r.ground_class == "attack"]

    summary: dict[str, Any] = {
        "dataset": "NUAA",
        "split": split,
        "thresholds": {
            "real_min": AUTH_PAD_REAL_MIN,
            "spoof_min": FROZEN_PAD_SPOOF_MIN,
            "min_valid": FROZEN_PAD_MIN_VALID,
            "method": FROZEN_PAD_METHOD,
            "window_s": FROZEN_PAD_WINDOW_S,
        },
        "timing": {
            "elapsed_s": elapsed_s,
            "n_images": len(image_rows),
            "s_per_image": (elapsed_s / len(image_rows)) if image_rows else None,
        },
        "recording_level_primary": {
            "n_recordings": len(recording_rows),
            "n_bona_fide_recordings": len(bf_rec),
            "n_attack_recordings": len(atk_rec),
            "outcome_counts": _outcome_counts(recording_rows, "pad_class"),
            "outcome_counts_bona_fide": _outcome_counts(bf_rec, "pad_class"),
            "outcome_counts_attack": _outcome_counts(atk_rec, "pad_class"),
            "metrics": pad_error_rates(ground_attack=rec_attack, accepted=rec_accepted),
            "by_pos": _breakdown_by_field(recording_rows, "pos"),
            "by_subject_id": _breakdown_by_field(recording_rows, "subject_id"),
        },
        "image_level_secondary": {
            "n_images": len(image_rows),
            "outcome_counts": _outcome_counts(image_rows, "image_pad_class"),
            "outcome_counts_bona_fide": _outcome_counts(
                [r for r in image_rows if r.ground_class == "bona_fide"],
                "image_pad_class",
            ),
            "outcome_counts_attack": _outcome_counts(
                [r for r in image_rows if r.ground_class == "attack"],
                "image_pad_class",
            ),
            "metrics": pad_error_rates(ground_attack=img_attack, accepted=img_accepted),
        },
    }
    return summary


def _fmt_rate(entry: dict[str, Any]) -> str:
    if not entry.get("denominator") or entry.get("rate") is None:
        return "n/a"
    r = entry["rate"]
    lo = entry.get("ci_lo")
    hi = entry.get("ci_hi")
    k = entry.get("numerator")
    n = entry.get("denominator")
    if lo is None or hi is None:
        return f"{r:.3f} ({k}/{n})"
    return f"{r:.3f} [{lo:.3f}, {hi:.3f}] ({k}/{n})"


def print_summary_table(summary: dict[str, Any]) -> None:
    rec = summary["recording_level_primary"]
    img = summary["image_level_secondary"]
    rec_m = rec["metrics"]
    img_m = img["metrics"]

    print("\n=== NUAA PAD evaluation (recording level — primary) ===")
    print(
        f"Recordings: {rec['n_recordings']} "
        f"(bona_fide={rec['n_bona_fide_recordings']} attack={rec['n_attack_recordings']})"
    )
    print(f"Outcomes: {rec['outcome_counts']}")
    print(
        f"Confusion: TP={rec_m['confusion']['TP']} FN={rec_m['confusion']['FN']} "
        f"TN={rec_m['confusion']['TN']} FP={rec_m['confusion']['FP']}"
    )
    print(f"APCER (print): {_fmt_rate(rec_m['apcer_print'])}")
    print(f"BPCER:         {_fmt_rate(rec_m['bpcer'])}")
    acer = rec_m["acer"]
    if acer.get("rate") is not None:
        print(
            f"ACER:          {acer['rate']:.3f} "
            f"[{acer.get('ci_lo', 0):.3f}, {acer.get('ci_hi', 0):.3f}] "
            f"(mean of APCER+BPCER CIs)"
        )

    print("\n=== NUAA PAD evaluation (image level — secondary) ===")
    print(f"Images: {img['n_images']}")
    print(f"Outcomes: {img['outcome_counts']}")
    print(
        f"Confusion: TP={img_m['confusion']['TP']} FN={img_m['confusion']['FN']} "
        f"TN={img_m['confusion']['TN']} FP={img_m['confusion']['FP']}"
    )
    print(f"APCER (print): {_fmt_rate(img_m['apcer_print'])}")
    print(f"BPCER:         {_fmt_rate(img_m['bpcer'])}")

    t = summary.get("timing") or {}
    if t.get("s_per_image") is not None:
        print(f"\nTiming: {t['elapsed_s']:.1f}s total, {t['s_per_image']:.3f}s/image")


def write_image_csv(path: Path, rows: Sequence[ImageScoreResult]) -> None:
    fieldnames = [
        "rel_path",
        "ground_class",
        "recording_key",
        "subject_id",
        "glasses",
        "pos",
        "session",
        "pic_no",
        "face_decision",
        "face_found",
        "real_score",
        "spoof_score",
        "fasnet_native_class",
        "fasnet_error",
        "image_pad_class",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "rel_path": r.rel_path,
                    "ground_class": r.ground_class,
                    "recording_key": r.recording_key,
                    "subject_id": r.subject_id,
                    "glasses": r.glasses,
                    "pos": r.pos,
                    "session": r.session,
                    "pic_no": r.pic_no,
                    "face_decision": r.face_decision,
                    "face_found": int(r.face_found),
                    "real_score": r.real_score,
                    "spoof_score": r.spoof_score,
                    "fasnet_native_class": r.fasnet_native_class,
                    "fasnet_error": r.fasnet_error,
                    "image_pad_class": r.image_pad_class,
                }
            )


def write_recording_csv(path: Path, rows: Sequence[RecordingAggregate]) -> None:
    fieldnames = [
        "recording_key",
        "ground_class",
        "subject_id",
        "glasses",
        "pos",
        "session",
        "n_images",
        "n_valid",
        "median_real",
        "pad_class",
        "accepted",
        "window_state",
        "exclusions",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "recording_key": r.recording_key,
                    "ground_class": r.ground_class,
                    "subject_id": r.subject_id,
                    "glasses": r.glasses,
                    "pos": r.pos,
                    "session": r.session,
                    "n_images": r.n_images,
                    "n_valid": r.n_valid,
                    "median_real": r.median_real,
                    "pad_class": r.pad_class,
                    "accepted": int(r.accepted),
                    "window_state": r.window_state,
                    "exclusions": json.dumps(r.exclusions, sort_keys=True),
                }
            )


class LivePadScorer:
    """SCRFD detect + FasNet analyze_full_frame (same gates as auth_pipeline PAD)."""

    def __init__(self) -> None:
        self.detector = create_scrfd_detector()
        self.fasnet = FasNetLiveness()
        self.fasnet.warm_up()

    def score_entry(self, image_path: Path, entry: NuaaIndexEntry) -> ImageScoreResult:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise OSError(f"cannot read image {image_path}")

        stem = image_path.stem
        meta = parse_nuaa_stem(stem)
        det = self.detector.detect(frame)
        face_decision = det.decision.value
        real_avg: float | None = None
        spoof_c: float | None = None
        fas_class: str | None = None
        fas_err: str | None = None

        if face_decision == "FACE_OK" and det.face_count == 1:
            fas = self.fasnet.analyze_full_frame(frame, det.faces[0].bbox)
            if fas.error:
                fas_err = str(fas.error)
            else:
                fas_class = fas.predicted_class.value
                real_avg = fas.real_score_avg
                spoof_c = fas.spoof_score_combined
                if fas.predicted_class == FasNetClass.ERROR:
                    fas_class = "ERROR"
        elif det.face_count == 0:
            face_decision = "NO_FACE"

        eval_row = eval_from_observation(
            face_decision=face_decision,
            fasnet_native_class=fas_class,
            fasnet_real_score_avg=real_avg,
            fasnet_spoof_score_combined=spoof_c,
            fasnet_error=fas_err,
        )
        if face_decision == "FACE_OK" and fas_class == FasNetClass.ERROR.value:
            eval_row["fasnet_native_class"] = "ERROR"

        img_class = per_image_pad_class(
            face_decision=face_decision,
            real_score=real_avg,
            spoof_score=spoof_c,
            fasnet_error=fas_err,
        )
        return ImageScoreResult(
            rel_path=entry.rel_path,
            ground_class=entry.ground_class,
            subject_id=meta.subject_id,
            glasses=meta.glasses,
            pos=meta.pos,
            session=meta.session,
            pic_no=meta.pic_no,
            recording_key=meta.recording_key,
            face_decision=face_decision,
            face_found=face_decision == "FACE_OK" and det.face_count == 1,
            real_score=real_avg,
            spoof_score=spoof_c,
            fasnet_native_class=fas_class,
            fasnet_error=fas_err,
            image_pad_class=img_class,
            eval_row=eval_row,
        )


def run_evaluation(
    *,
    root: Path,
    split: str,
    limit: int | None,
    out_dir: Path,
    scorer: ImageScorer,
    progress_every: int = 200,
) -> dict[str, Any]:
    entries = load_nuaa_index(root, split=split, limit=limit)
    if not entries:
        raise SystemExit("no index entries loaded")

    t0 = time.perf_counter()
    image_rows: list[ImageScoreResult] = []
    for i, entry in enumerate(entries, start=1):
        img_path = resolve_image_path(root, entry.rel_path, ground_class=entry.ground_class)
        image_rows.append(scorer.score_entry(img_path, entry))
        if progress_every > 0 and i % progress_every == 0:
            print(f"[progress] scored {i}/{len(entries)} images", flush=True)

    recording_rows: list[RecordingAggregate] = []
    for key, group in group_entries_by_recording(image_rows):
        recording_rows.append(aggregate_recording(group, recording_key=key))

    elapsed = time.perf_counter() - t0
    summary = build_summary(
        split=split,
        image_rows=image_rows,
        recording_rows=recording_rows,
        elapsed_s=elapsed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_image_csv(out_dir / "per_image.csv", image_rows)
    write_recording_csv(out_dir / "per_recording.csv", recording_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_summary_table(summary)
    return summary


def default_out_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(__file__).resolve().parent / "attempt_logs" / f"nuaa_eval_{stamp}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate frozen PAD on NUAA still images.")
    p.add_argument("--split", choices=("test", "train"), default="test")
    p.add_argument("--limit", type=int, default=None, help="Cap total indexed images (client+attack).")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: attempt_logs/nuaa_eval_<timestamp>/).",
    )
    p.add_argument("--root", type=Path, default=NUAA_ROOT, help="NUAA raw dataset root.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or default_out_dir()
    print(
        f"[INFO] NUAA PAD eval split={args.split} limit={args.limit} "
        f"root={args.root} out={out_dir}",
        flush=True,
    )
    print(
        f"[INFO] thresholds REAL>={AUTH_PAD_REAL_MIN} SPOOF>={FROZEN_PAD_SPOOF_MIN} "
        f"min_valid={FROZEN_PAD_MIN_VALID} method={FROZEN_PAD_METHOD}",
        flush=True,
    )
    scorer = LivePadScorer()
    run_evaluation(
        root=args.root,
        split=args.split,
        limit=args.limit,
        out_dir=out_dir,
        scorer=scorer,
    )
    print(f"[INFO] Wrote outputs under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())