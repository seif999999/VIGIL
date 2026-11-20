"""Evaluate frozen PASSIVE PAD on CelebA-Spoof HF test parquet shards (image level)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq

from eval_nuaa_pad import (
    GroundClass,
    ImagePadClass,
    _fmt_rate,
    confusion_from_labels,
    pad_error_rates,
    per_image_pad_class,
)
from fasnet_liveness import FasNetClass, FasNetLiveness
from live_research_e2e_auth import create_scrfd_detector
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_METHOD,
    FROZEN_PAD_MIN_VALID,
    FROZEN_PAD_SPOOF_MIN,
    eval_from_observation,
)

CELEBA_ROOT = (
    Path(__file__).resolve().parent
    / "data"
    / "public_datasets"
    / "CelebA_Spoof_HF_test"
)


@dataclass
class CelebaImageScoreResult:
    shard: str
    row_index: int
    ground_class: GroundClass
    class_label: str
    face_decision: str
    face_found: bool
    real_score: float | None
    spoof_score: float | None
    fasnet_native_class: str | None
    fasnet_error: str | None
    image_pad_class: ImagePadClass


class CelebaRowScorer(Protocol):
    def score_row(
        self,
        *,
        shard: str,
        row_index: int,
        ground_class: GroundClass,
        class_label: str,
        frame: np.ndarray,
    ) -> CelebaImageScoreResult: ...


def parse_ground_class(class_label: str) -> GroundClass:
    c = class_label.strip().lower()
    if c == "live":
        return "bona_fide"
    if c == "spoof":
        return "attack"
    raise ValueError(f"unknown Class label {class_label!r}")


def filepath_to_bytes(filepath: Any) -> bytes | None:
    if filepath is None:
        return None
    if isinstance(filepath, dict):
        raw = filepath.get("bytes")
    else:
        try:
            py = filepath.as_py() if hasattr(filepath, "as_py") else filepath
        except (TypeError, ValueError):
            py = filepath
        raw = py.get("bytes") if isinstance(py, dict) else None
    if not raw:
        return None
    if isinstance(raw, memoryview):
        raw = bytes(raw)
    return bytes(raw)


def decode_image_bytes(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def list_parquet_shards(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob("*.parquet"))


def iter_celeba_images(
    data_dir: Path,
    *,
    limit: int | None = None,
) -> Iterator[tuple[str, int, GroundClass, str, np.ndarray]]:
    """Yield (shard_name, row_index, ground_class, class_label, bgr_frame)."""
    shards = list_parquet_shards(data_dir)
    if not shards:
        return
    total = 0
    for shard_path in shards:
        shard_name = shard_path.name
        pf = pq.ParquetFile(shard_path)
        row_in_shard = 0
        for batch in pf.iter_batches(batch_size=32, columns=["Filepath", "Class"]):
            columns = batch.to_pydict()
            classes = columns["Class"]
            filepaths = columns["Filepath"]
            for class_label, filepath in zip(classes, filepaths, strict=True):
                ground = parse_ground_class(str(class_label))
                raw = filepath_to_bytes(filepath)
                if raw is None:
                    raise ValueError(
                        f"{shard_name} row {row_in_shard}: missing image bytes in Filepath"
                    )
                frame = decode_image_bytes(raw)
                if frame is None:
                    raise ValueError(
                        f"{shard_name} row {row_in_shard}: imdecode failed"
                    )
                yield shard_name, row_in_shard, ground, str(class_label), frame
                row_in_shard += 1
                total += 1
                if limit is not None and total >= limit:
                    return


def _outcome_counts(rows: Sequence[CelebaImageScoreResult], attr: str) -> dict[str, int]:
    c: Counter[str] = Counter()
    for row in rows:
        c[str(getattr(row, attr))] += 1
    return dict(c)


def _metrics_block(rows: Sequence[CelebaImageScoreResult]) -> dict[str, Any]:
    ground_attack = [r.ground_class == "attack" for r in rows]
    accepted = [r.image_pad_class == "REAL" for r in rows]
    return {
        "n_images": len(rows),
        "outcome_counts": _outcome_counts(rows, "image_pad_class"),
        "outcome_counts_bona_fide": _outcome_counts(
            [r for r in rows if r.ground_class == "bona_fide"],
            "image_pad_class",
        ),
        "outcome_counts_attack": _outcome_counts(
            [r for r in rows if r.ground_class == "attack"],
            "image_pad_class",
        ),
        "metrics": pad_error_rates(ground_attack=ground_attack, accepted=accepted),
    }


def build_summary(
    *,
    image_rows: Sequence[CelebaImageScoreResult],
    elapsed_s: float,
    data_dir: Path,
) -> dict[str, Any]:
    no_face_excluded = [r for r in image_rows if r.image_pad_class != "NO_FACE"]
    n_bf = sum(1 for r in image_rows if r.ground_class == "bona_fide")
    n_atk = sum(1 for r in image_rows if r.ground_class == "attack")
    return {
        "dataset": "CelebA-Spoof",
        "source": "Ar4ikov/celebA_spoof (HF test shards)",
        "data_dir": str(data_dir),
        "thresholds": {
            "real_min": AUTH_PAD_REAL_MIN,
            "spoof_min": FROZEN_PAD_SPOOF_MIN,
            "min_valid": FROZEN_PAD_MIN_VALID,
            "method": FROZEN_PAD_METHOD,
            "note": "image-level only; accepted=REAL",
        },
        "timing": {
            "elapsed_s": elapsed_s,
            "n_images": len(image_rows),
            "s_per_image": (elapsed_s / len(image_rows)) if image_rows else None,
        },
        "image_level_all": {
            "n_images": len(image_rows),
            "n_bona_fide": n_bf,
            "n_attack": n_atk,
            **_metrics_block(image_rows),
        },
        "image_level_excluding_no_face": _metrics_block(no_face_excluded),
    }


def print_summary_table(summary: dict[str, Any]) -> None:
    all_block = summary["image_level_all"]
    ex_block = summary["image_level_excluding_no_face"]
    all_m = all_block["metrics"]
    ex_m = ex_block["metrics"]

    print("\n=== CelebA-Spoof PAD (image level — all images) ===")
    print(
        f"Images: {all_block['n_images']} "
        f"(bona_fide={all_block['n_bona_fide']} attack={all_block['n_attack']})"
    )
    print(f"Outcomes: {all_block['outcome_counts']}")
    print(f"Bona fide outcomes: {all_block['outcome_counts_bona_fide']}")
    print(f"Attack outcomes: {all_block['outcome_counts_attack']}")
    print(
        f"Confusion: TP={all_m['confusion']['TP']} FN={all_m['confusion']['FN']} "
        f"TN={all_m['confusion']['TN']} FP={all_m['confusion']['FP']}"
    )
    print(f"APCER (all spoof): {_fmt_rate(all_m['apcer_print'])}")
    print(f"BPCER:             {_fmt_rate(all_m['bpcer'])}")
    acer = all_m["acer"]
    if acer.get("rate") is not None:
        print(
            f"ACER:              {acer['rate']:.3f} "
            f"[{acer.get('ci_lo', 0):.3f}, {acer.get('ci_hi', 0):.3f}] "
            f"(mean of APCER+BPCER CIs)"
        )

    print("\n=== CelebA-Spoof PAD (image level — excluding NO_FACE) ===")
    print(f"Images: {ex_block['n_images']}")
    print(f"Outcomes: {ex_block['outcome_counts']}")
    print(
        f"Confusion: TP={ex_m['confusion']['TP']} FN={ex_m['confusion']['FN']} "
        f"TN={ex_m['confusion']['TN']} FP={ex_m['confusion']['FP']}"
    )
    print(f"APCER (all spoof): {_fmt_rate(ex_m['apcer_print'])}")
    print(f"BPCER:             {_fmt_rate(ex_m['bpcer'])}")

    t = summary.get("timing") or {}
    if t.get("s_per_image") is not None:
        print(f"\nTiming: {t['elapsed_s']:.1f}s total, {t['s_per_image']:.3f}s/image")


def write_image_csv(path: Path, rows: Sequence[CelebaImageScoreResult]) -> None:
    fieldnames = [
        "shard",
        "row_index",
        "class_label",
        "ground_class",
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
                    "shard": r.shard,
                    "row_index": r.row_index,
                    "class_label": r.class_label,
                    "ground_class": r.ground_class,
                    "face_decision": r.face_decision,
                    "face_found": int(r.face_found),
                    "real_score": r.real_score,
                    "spoof_score": r.spoof_score,
                    "fasnet_native_class": r.fasnet_native_class,
                    "fasnet_error": r.fasnet_error,
                    "image_pad_class": r.image_pad_class,
                }
            )


def score_frame_pad(
    frame: np.ndarray,
    *,
    detector: Any,
    fasnet: FasNetLiveness,
) -> tuple[str, bool, float | None, float | None, str | None, str | None, ImagePadClass]:
    det = detector.detect(frame)
    face_decision = det.decision.value
    real_avg: float | None = None
    spoof_c: float | None = None
    fas_class: str | None = None
    fas_err: str | None = None

    if face_decision == "FACE_OK" and det.face_count == 1:
        fas = fasnet.analyze_full_frame(frame, det.faces[0].bbox)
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

    eval_from_observation(
        face_decision=face_decision,
        fasnet_native_class=fas_class,
        fasnet_real_score_avg=real_avg,
        fasnet_spoof_score_combined=spoof_c,
        fasnet_error=fas_err,
    )
    if face_decision == "FACE_OK" and fas_class == FasNetClass.ERROR.value:
        pass

    img_class = per_image_pad_class(
        face_decision=face_decision,
        real_score=real_avg,
        spoof_score=spoof_c,
        fasnet_error=fas_err,
    )
    face_found = face_decision == "FACE_OK" and det.face_count == 1
    return face_decision, face_found, real_avg, spoof_c, fas_class, fas_err, img_class


class LiveCelebaPadScorer:
    """SCRFD detect + FasNet (same gates as eval_nuaa_pad LivePadScorer)."""

    def __init__(self) -> None:
        self.detector = create_scrfd_detector()
        self.fasnet = FasNetLiveness()
        self.fasnet.warm_up()

    def score_row(
        self,
        *,
        shard: str,
        row_index: int,
        ground_class: GroundClass,
        class_label: str,
        frame: np.ndarray,
    ) -> CelebaImageScoreResult:
        (
            face_decision,
            face_found,
            real_avg,
            spoof_c,
            fas_class,
            fas_err,
            img_class,
        ) = score_frame_pad(frame, detector=self.detector, fasnet=self.fasnet)
        return CelebaImageScoreResult(
            shard=shard,
            row_index=row_index,
            ground_class=ground_class,
            class_label=class_label,
            face_decision=face_decision,
            face_found=face_found,
            real_score=real_avg,
            spoof_score=spoof_c,
            fasnet_native_class=fas_class,
            fasnet_error=fas_err,
            image_pad_class=img_class,
        )


def run_evaluation(
    *,
    data_dir: Path,
    limit: int | None,
    out_dir: Path,
    scorer: CelebaRowScorer,
    progress_every: int = 500,
) -> dict[str, Any]:
    shards = list_parquet_shards(data_dir)
    if not shards:
        raise SystemExit(f"no parquet shards in {data_dir}")

    t0 = time.perf_counter()
    image_rows: list[CelebaImageScoreResult] = []
    for i, (shard, row_index, ground, class_label, frame) in enumerate(
        iter_celeba_images(data_dir, limit=limit),
        start=1,
    ):
        image_rows.append(
            scorer.score_row(
                shard=shard,
                row_index=row_index,
                ground_class=ground,
                class_label=class_label,
                frame=frame,
            )
        )
        if progress_every > 0 and i % progress_every == 0:
            print(f"[progress] scored {i} images", flush=True)

    if not image_rows:
        raise SystemExit("no images scored")

    elapsed = time.perf_counter() - t0
    summary = build_summary(image_rows=image_rows, elapsed_s=elapsed, data_dir=data_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_image_csv(out_dir / "per_image.csv", image_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_summary_table(summary)
    return summary


def default_out_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(__file__).resolve().parent / "attempt_logs" / f"celeba_spoof_eval_{stamp}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate frozen PAD on CelebA-Spoof HF parquet test shards."
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=CELEBA_ROOT,
        help="Directory containing *.parquet test shards.",
    )
    p.add_argument("--limit", type=int, default=None, help="Cap total images across shards.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: attempt_logs/celeba_spoof_eval_<timestamp>/).",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or default_out_dir()
    print(
        f"[INFO] CelebA-Spoof PAD eval limit={args.limit} "
        f"data_dir={args.data_dir} out={out_dir}",
        flush=True,
    )
    print(
        f"[INFO] thresholds REAL>={AUTH_PAD_REAL_MIN} SPOOF>={FROZEN_PAD_SPOOF_MIN} "
        f"min_valid={FROZEN_PAD_MIN_VALID} method={FROZEN_PAD_METHOD}",
        flush=True,
    )
    scorer = LiveCelebaPadScorer()
    run_evaluation(
        data_dir=args.data_dir,
        limit=args.limit,
        out_dir=out_dir,
        scorer=scorer,
    )
    print(f"[INFO] Wrote outputs under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())