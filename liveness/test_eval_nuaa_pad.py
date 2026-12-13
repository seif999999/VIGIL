"""Unit tests for NUAA PAD evaluation (no live models)."""

from __future__ import annotations

import unittest

from analyze_fasnet_temporal_aggregation import WindowDecision
from eval_nuaa_pad import (
    ImageScoreResult,
    aggregate_recording,
    confusion_from_labels,
    group_entries_by_recording,
    pad_error_rates,
    parse_nuaa_stem,
    per_image_pad_class,
    recording_pad_class,
)
from evaluate_sessions import wilson_interval
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_MIN_VALID,
    FROZEN_PAD_SPOOF_MIN,
    eval_from_observation,
)


def _img_row(
    *,
    recording_key: str = "0001_01_05_03",
    ground_class: str = "bona_fide",
    face_decision: str = "FACE_OK",
    real: float | None = 0.5,
    spoof: float | None = 0.5,
    native: str = "SPOOF",
    line_suffix: int = 1,
) -> ImageScoreResult:
    stem = f"{recording_key}_{line_suffix:03d}"
    parts = recording_key.split("_")
    eval_row = eval_from_observation(
        face_decision=face_decision,
        fasnet_native_class=native if face_decision == "FACE_OK" else None,
        fasnet_real_score_avg=real if face_decision == "FACE_OK" else None,
        fasnet_spoof_score_combined=spoof if face_decision == "FACE_OK" else None,
        fasnet_error=None,
    )
    pad = per_image_pad_class(
        face_decision=face_decision,
        real_score=real if face_decision == "FACE_OK" else None,
        spoof_score=spoof if face_decision == "FACE_OK" else None,
        fasnet_error=None,
    )
    return ImageScoreResult(
        rel_path=f"{parts[0]}/{stem}.jpg",
        ground_class=ground_class,  # type: ignore[arg-type]
        subject_id=parts[0],
        glasses=parts[1],
        pos=parts[2],
        session=parts[3],
        pic_no=line_suffix,
        recording_key=recording_key,
        face_decision=face_decision,
        face_found=face_decision == "FACE_OK",
        real_score=real if face_decision == "FACE_OK" else None,
        spoof_score=spoof if face_decision == "FACE_OK" else None,
        fasnet_native_class=native if face_decision == "FACE_OK" else None,
        fasnet_error=None,
        image_pad_class=pad,
        eval_row=eval_row,
    )


class ParseAndGroupTests(unittest.TestCase):
    def test_parse_stem(self) -> None:
        meta = parse_nuaa_stem("0010_01_05_03_115")
        self.assertEqual(meta.recording_key, "0010_01_05_03")
        self.assertEqual(meta.pic_no, 115)
        self.assertEqual(meta.pos, "05")

    def test_group_preserves_index_order(self) -> None:
        rows = [
            _img_row(recording_key="0001_01_05_03", line_suffix=1),
            _img_row(recording_key="0002_01_05_03", line_suffix=2),
            _img_row(recording_key="0001_01_05_03", line_suffix=3),
        ]
        grouped = group_entries_by_recording(rows)
        self.assertEqual([k for k, _ in grouped], ["0001_01_05_03", "0002_01_05_03"])
        self.assertEqual(len(grouped[0][1]), 2)


class PerImageDecisionTests(unittest.TestCase):
    def test_real_at_threshold(self) -> None:
        self.assertEqual(
            per_image_pad_class(
                face_decision="FACE_OK",
                real_score=AUTH_PAD_REAL_MIN,
                spoof_score=0.1,
                fasnet_error=None,
            ),
            "REAL",
        )

    def test_spoof_at_threshold(self) -> None:
        self.assertEqual(
            per_image_pad_class(
                face_decision="FACE_OK",
                real_score=0.5,
                spoof_score=FROZEN_PAD_SPOOF_MIN,
                fasnet_error=None,
            ),
            "SPOOF",
        )

    def test_no_face(self) -> None:
        self.assertEqual(
            per_image_pad_class(
                face_decision="NO_FACE",
                real_score=None,
                spoof_score=None,
                fasnet_error=None,
            ),
            "NO_FACE",
        )


class RecordingDecisionTests(unittest.TestCase):
    def test_median_real_accept(self) -> None:
        frames = [
            _img_row(real=0.995, spoof=0.05, native="REAL", line_suffix=i)
            for i in range(1, 7)
        ]
        rec = aggregate_recording(frames, recording_key="0001_01_05_03")
        self.assertEqual(rec.pad_class, "REAL")
        self.assertTrue(rec.accepted)
        self.assertGreaterEqual(rec.n_valid, FROZEN_PAD_MIN_VALID)

    def test_insufficient_valid_no_decision(self) -> None:
        frames = [_img_row(real=0.995, spoof=0.05, native="REAL", line_suffix=i) for i in (1, 2)]
        rec = aggregate_recording(frames, recording_key="0001_01_05_03")
        self.assertEqual(rec.pad_class, "NO_DECISION")
        self.assertFalse(rec.accepted)
        self.assertLess(rec.n_valid, FROZEN_PAD_MIN_VALID)

    def test_all_no_face_recording(self) -> None:
        frames = [
            _img_row(face_decision="NO_FACE", real=None, spoof=None, line_suffix=i)
            for i in range(1, 8)
        ]
        rec = aggregate_recording(frames, recording_key="0001_01_05_03")
        self.assertEqual(rec.pad_class, "NO_FACE")
        self.assertFalse(rec.accepted)

    def test_recording_pad_class_maps_invalid(self) -> None:
        d = WindowDecision(
            state="INVALID",
            method="median_real",
            window_s=5.0,
            n_frames=3,
            n_valid=2,
            exclusions={"NO_FACE": 1},
            mean_real=0.9,
            median_real=0.9,
            time_to_decision_s=None,
            t0=None,
            t1=None,
        )
        self.assertEqual(recording_pad_class(d), "NO_DECISION")


class ConfusionAndWilsonTests(unittest.TestCase):
    def test_confusion_attack_positive(self) -> None:
        ground = [True, True, False, False]
        accepted = [False, True, True, False]
        cm = confusion_from_labels(ground_attack=ground, accepted=accepted)
        self.assertEqual(cm, {"TP": 1, "FN": 1, "TN": 1, "FP": 1})

    def test_apcer_bpcer_acer(self) -> None:
        ground = [True, True, True, True, False, False]
        accepted = [False, True, False, False, True, False]
        rates = pad_error_rates(ground_attack=ground, accepted=accepted)
        self.assertEqual(rates["apcer_print"]["numerator"], 1)
        self.assertEqual(rates["apcer_print"]["denominator"], 4)
        self.assertEqual(rates["bpcer"]["numerator"], 1)
        self.assertEqual(rates["bpcer"]["denominator"], 2)
        self.assertAlmostEqual(rates["acer"]["rate"], 0.375, places=6)

    def test_wilson_zero_denominator(self) -> None:
        rate, lo, hi = wilson_interval(0, 0)
        self.assertIsNone(rate)
        self.assertIsNone(lo)
        self.assertIsNone(hi)


class FakeScorerFlowTests(unittest.TestCase):
    def test_end_to_end_metrics_without_models(self) -> None:
        atk = [
            _img_row(ground_class="attack", real=0.2, spoof=0.9, native="SPOOF", line_suffix=i)
            for i in range(1, 6)
        ]
        bf = [
            _img_row(ground_class="bona_fide", real=0.99, native="REAL", line_suffix=i)
            for i in range(1, 6)
        ]
        recs = [
            aggregate_recording(atk, recording_key="0001_01_05_03"),
            aggregate_recording(bf, recording_key="0002_01_05_03"),
        ]
        rates = pad_error_rates(
            ground_attack=[r.ground_class == "attack" for r in recs],
            accepted=[r.accepted for r in recs],
        )
        self.assertEqual(rates["confusion"]["TP"], 1)
        self.assertEqual(rates["confusion"]["TN"], 1)
        self.assertEqual(rates["apcer_print"]["rate"], 0.0)
        self.assertEqual(rates["bpcer"]["rate"], 0.0)


if __name__ == "__main__":
    unittest.main()