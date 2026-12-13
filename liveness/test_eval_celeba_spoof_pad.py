"""Unit tests for CelebA-Spoof PAD evaluation (no live models)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from eval_celeba_spoof_pad import (
    CelebaImageScoreResult,
    build_summary,
    confusion_from_labels,
    decode_image_bytes,
    iter_celeba_images,
    parse_ground_class,
    print_summary_table,
    run_evaluation,
)
from eval_nuaa_pad import pad_error_rates, per_image_pad_class
from research_e2e_pad import eval_from_observation


def _tiny_png_bytes() -> bytes:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[8:24, 8:24] = (200, 180, 160)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _write_synthetic_shard(path: Path, rows: list[str]) -> None:
    """rows: Class column values (live or spoof)."""
    filepaths = [{"bytes": _tiny_png_bytes(), "path": None} for _ in rows]
    table = pa.table(
        {
            "Filepath": filepaths,
            "Bbox": [[0, 0, 10, 10]] * len(rows),
            "Class": rows,
        }
    )
    pq.write_table(table, path)


class FakeCelebaScorer:
    def score_row(
        self,
        *,
        shard: str,
        row_index: int,
        ground_class,
        class_label: str,
        frame: np.ndarray,
    ) -> CelebaImageScoreResult:
        _ = frame
        if row_index == 2:
            key = "no_face"
        elif ground_class == "attack":
            key = "spoof"
        else:
            key = "real"
        if key == "no_face":
            fd, real, spoof, native = "NO_FACE", None, None, None
        elif key == "uncertain":
            fd, real, spoof, native = "FACE_OK", 0.5, 0.5, "SPOOF"
        elif key == "spoof":
            fd, real, spoof, native = "FACE_OK", 0.2, 0.95, "SPOOF"
        else:
            fd, real, spoof, native = "FACE_OK", 0.99, 0.05, "REAL"
        pad = per_image_pad_class(
            face_decision=fd,
            real_score=real,
            spoof_score=spoof,
            fasnet_error=None,
        )
        eval_from_observation(
            face_decision=fd,
            fasnet_native_class=native,
            fasnet_real_score_avg=real,
            fasnet_spoof_score_combined=spoof,
            fasnet_error=None,
        )
        return CelebaImageScoreResult(
            shard=shard,
            row_index=row_index,
            ground_class=ground_class,
            class_label=class_label,
            face_decision=fd,
            face_found=fd == "FACE_OK",
            real_score=real,
            spoof_score=spoof,
            fasnet_native_class=native,
            fasnet_error=None,
            image_pad_class=pad,
        )


class GroundClassTests(unittest.TestCase):
    def test_live_spoof_mapping(self) -> None:
        self.assertEqual(parse_ground_class("live"), "bona_fide")
        self.assertEqual(parse_ground_class("spoof"), "attack")
        self.assertEqual(parse_ground_class("  LIVE  "), "bona_fide")


class DecodeTests(unittest.TestCase):
    def test_roundtrip_png(self) -> None:
        raw = _tiny_png_bytes()
        frame = decode_image_bytes(raw)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape[2], 3)


class SummaryTests(unittest.TestCase):
    def test_excluding_no_face_changes_denominator(self) -> None:
        rows = [
            CelebaImageScoreResult(
                shard="s.parquet",
                row_index=0,
                ground_class="attack",
                class_label="spoof",
                face_decision="NO_FACE",
                face_found=False,
                real_score=None,
                spoof_score=None,
                fasnet_native_class=None,
                fasnet_error=None,
                image_pad_class="NO_FACE",
            ),
            CelebaImageScoreResult(
                shard="s.parquet",
                row_index=1,
                ground_class="bona_fide",
                class_label="live",
                face_decision="FACE_OK",
                face_found=True,
                real_score=0.99,
                spoof_score=0.05,
                fasnet_native_class="REAL",
                fasnet_error=None,
                image_pad_class="REAL",
            ),
        ]
        summary = build_summary(image_rows=rows, elapsed_s=1.0, data_dir=Path("."))
        self.assertEqual(summary["image_level_all"]["n_images"], 2)
        self.assertEqual(summary["image_level_excluding_no_face"]["n_images"], 1)
        ex_m = summary["image_level_excluding_no_face"]["metrics"]
        self.assertEqual(ex_m["confusion"]["TN"], 1)
        self.assertEqual(ex_m["confusion"]["TP"], 0)

    def test_print_summary_smoke(self) -> None:
        rows = [
            CelebaImageScoreResult(
                shard="s.parquet",
                row_index=0,
                ground_class="attack",
                class_label="spoof",
                face_decision="FACE_OK",
                face_found=True,
                real_score=0.1,
                spoof_score=0.9,
                fasnet_native_class="SPOOF",
                fasnet_error=None,
                image_pad_class="SPOOF",
            ),
        ]
        summary = build_summary(image_rows=rows, elapsed_s=0.5, data_dir=Path("."))
        print_summary_table(summary)


class ParquetFlowTests(unittest.TestCase):
    def test_iter_and_run_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            shard = data_dir / "test-00000-of-00001.parquet"
            _write_synthetic_shard(shard, ["live", "spoof", "live"])
            items = list(iter_celeba_images(data_dir, limit=10))
            self.assertEqual(len(items), 3)
            self.assertEqual(items[0][0], shard.name)
            self.assertEqual(items[0][1], 0)

            out_dir = data_dir / "out"
            summary = run_evaluation(
                data_dir=data_dir,
                limit=None,
                out_dir=out_dir,
                scorer=FakeCelebaScorer(),
                progress_every=0,
            )
            self.assertTrue((out_dir / "per_image.csv").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertEqual(summary["image_level_all"]["n_images"], 3)

    def test_fake_scorer_metrics(self) -> None:
        atk = FakeCelebaScorer().score_row(
            shard="a",
            row_index=1,
            ground_class="attack",
            class_label="spoof",
            frame=np.zeros((8, 8, 3), dtype=np.uint8),
        )
        bf = FakeCelebaScorer().score_row(
            shard="a",
            row_index=0,
            ground_class="bona_fide",
            class_label="live",
            frame=np.zeros((8, 8, 3), dtype=np.uint8),
        )
        rates = pad_error_rates(
            ground_attack=[atk.ground_class == "attack", bf.ground_class == "attack"],
            accepted=[atk.image_pad_class == "REAL", bf.image_pad_class == "REAL"],
        )
        self.assertEqual(rates["confusion"]["TP"], 1)
        self.assertEqual(rates["confusion"]["TN"], 1)
        cm = confusion_from_labels(
            ground_attack=[True, False],
            accepted=[False, True],
        )
        self.assertEqual(cm["TP"], 1)


if __name__ == "__main__":
    unittest.main()