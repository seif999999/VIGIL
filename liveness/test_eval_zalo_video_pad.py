from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eval_zalo_video_pad as zalo


def frame(face: str, real: float | None = None, spoof: float | None = None,
          *, error: str | None = None) -> tuple:
    native = "REAL" if real is not None else None
    return face, face == "FACE_OK", real, spoof, native, error, ""


class ZaloVideoPadTests(unittest.TestCase):
    def test_label_parser_uses_csv_order_and_preflights_selected_videos(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train" / "train"
            videos = train / "videos"
            videos.mkdir(parents=True)
            (videos / "2.mp4").touch()
            labels = train / "label.csv"
            labels.write_text("fname,liveness_score\n2.mp4,0\n1.mp4,1\n",
                              encoding="utf-8-sig")
            self.assertEqual(zalo.load_entries(root, 1), [(videos / "2.mp4", 0)])
            with self.assertRaisesRegex(FileNotFoundError, "1.mp4"):
                zalo.load_entries(root)
            (videos / "1.mp4").touch()
            self.assertEqual(zalo.load_entries(root), [(videos / "2.mp4", 0),
                                                       (videos / "1.mp4", 1)])

    def test_label_parser_rejects_invalid_schema_labels_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train" / "train"
            train.mkdir(parents=True)
            labels = train / "label.csv"
            for contents, expected in [
                ("fname,label\na.mp4,1", "Unexpected header"),
                ("fname,liveness_score\na.mp4,0.5", "Invalid name or label"),
                ("fname,liveness_score\n../a.mp4,1", "Invalid name or label"),
                ("fname,liveness_score\na.mp4,0\nA.mp4,1", "Duplicate filename"),
            ]:
                with self.subTest(expected=expected):
                    labels.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, expected):
                        zalo.load_entries(root)

    def score(self, observations: list[tuple], *, reported_count: int | None = None):
        capture = Mock()
        capture.get.side_effect = {
            zalo.cv2.CAP_PROP_FPS: 2.0,
            zalo.cv2.CAP_PROP_FRAME_COUNT: (
                len(observations) if reported_count is None else reported_count
            ),
        }.__getitem__
        capture.read.side_effect = [
            *((True, observation) for observation in observations),
            (False, None),
        ]
        scorer = Mock(side_effect=lambda observation: observation)
        with patch.object(zalo.cv2, "VideoCapture", return_value=capture):
            try:
                return zalo.score_video(Path("clip.mp4"), 0, scorer)
            finally:
                self.assertEqual(scorer.call_count, len(observations))
                capture.release.assert_called_once_with()

    def test_median_uses_all_frames_and_excludes_unusable_scores(self):
        result = self.score([
            frame("FACE_OK", 0.01, 0.99),
            frame("NO_FACE"),
            frame("FACE_OK", 0.99, 0.01),
            frame("FACE_OK", 0.01, 0.99, error="model failed"),
            frame("MULTIPLE_FACES", 0.01, 0.99),
            frame("FACE_OK", 1.0, 0.0),
        ])
        self.assertEqual((result.n_frames, result.n_face_frames), (6, 5))
        self.assertEqual((result.median_real, result.seconds), (0.99, 3.0))
        self.assertEqual((result.decision, result.outcome), ("REAL", "FN"))

    def test_spoof_threshold_and_missing_score_distinctions(self):
        cases = [
            ([frame("FACE_OK", 0.15, 0.85)], "SPOOF"),
            ([frame("FACE_OK", 0.989, 0.011)], "UNCERTAIN"),
            ([frame("FACE_OK", error="model failed")], "UNCERTAIN"),
            ([frame("MULTIPLE_FACES")], "UNCERTAIN"),
            ([frame("NO_FACE"), frame("NO_FACE")], "NO_FACE"),
        ]
        for observations, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(self.score(observations).decision, expected)

    def test_decode_failures_are_not_no_face_attempts(self):
        with self.assertRaisesRegex(ValueError, "no decodable frames"):
            self.score([])
        with self.assertRaisesRegex(ValueError, "Decoded 1 of 2"):
            self.score([frame("NO_FACE")], reported_count=2)

    def test_outputs_include_both_populations_and_expected_rates(self):
        attempts = [(0, "SPOOF"), (0, "REAL"), (0, "NO_FACE"),
                    (1, "REAL"), (1, "UNCERTAIN"), (1, "NO_FACE")]
        rows = [
            zalo.VideoResult(f"{index}.mp4", label, 10 + index, 0, None,
                             decision, (10 + index) / 5)
            for index, (label, decision) in enumerate(attempts)
        ]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            text = zalo.write_outputs(out, rows)
            self.assertEqual((out / "summary.txt").read_text(encoding="utf-8"), text)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            with (out / "per_video.csv").open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(tuple(reader.fieldnames), zalo.CSV_FIELDS)
                self.assertEqual([row["outcome"] for row in reader],
                                 ["TP", "FN", "TP", "TN", "FP", "FP"])
        included = summary["with_no_face"]
        excluded = summary["without_no_face"]
        self.assertEqual(included["confusion"], {"TP": 2, "FN": 1, "TN": 1, "FP": 2})
        self.assertEqual(excluded["confusion"], {"TP": 1, "FN": 1, "TN": 1, "FP": 1})
        self.assertEqual(included["decisions"]["UNCERTAIN"], 1)
        self.assertEqual(included["decisions"]["NO_FACE"], 2)
        self.assertEqual(included["apcer"]["rate"], 1 / 3)
        self.assertEqual(included["bpcer"]["rate"], 2 / 3)
        self.assertAlmostEqual(included["apcer"]["wilson_95_ci"][0], 0.06149, places=4)
        self.assertEqual(excluded["acer"], 0.5)
        self.assertEqual(summary["frames_per_video"]["median"], 12.5)
        self.assertEqual(summary["seconds_per_video"]["max"], 3)

    def test_metrics_are_undefined_without_a_class(self):
        summary = zalo.build_summary([zalo.VideoResult("x.mp4", 0, 1, 0, None, "NO_FACE", None)])
        self.assertIsNone(summary["with_no_face"]["bpcer"]["wilson_95_ci"])
        self.assertIsNone(summary["with_no_face"]["acer"])
        self.assertIsNone(summary["without_no_face"]["apcer"]["rate"])
        self.assertEqual(summary["missing_video_durations"], 1)

    def test_interruption_flushes_and_resume_scores_only_missing_videos(self):
        entries = [(Path("attack.mp4"), 0), (Path("real.mp4"), 1)]
        first = zalo.VideoResult("attack.mp4", 0, 10, 8, 0.995, "REAL", 2.0)
        second = zalo.VideoResult("real.mp4", 1, 15, 12, 0.96, "UNCERTAIN", 3.0)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            checkpoint = out / "per_video.csv"

            def interrupt_after_first(path, label, scorer):
                if path.name == first.fname:
                    return first
                self.assertIn("attack.mp4", checkpoint.read_text(encoding="utf-8"))
                raise KeyboardInterrupt

            scorer = Mock()
            with patch.object(zalo, "score_video", side_effect=interrupt_after_first):
                with self.assertRaises(KeyboardInterrupt):
                    zalo.run_evaluation(entries, out, scorer)
            self.assertFalse((out / "summary.json").exists())
            with checkpoint.open("ab") as file:
                file.write(b"real.mp4,1,15")

            with patch.object(zalo, "score_video", return_value=second) as score:
                zalo.run_evaluation(entries, out, scorer, resume=True)
                score.assert_called_once_with(*entries[1], scorer)
            with patch.object(zalo, "make_scorer") as factory:
                zalo.run_evaluation(entries, out, resume=True)
                factory.assert_not_called()
            with checkpoint.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([(r["fname"], r["seconds"]) for r in rows],
                             [("attack.mp4", "2.0"), ("real.mp4", "3.0")])
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["missing_runtime_rows"], 0)
            self.assertEqual(summary["accepted_attack_filenames"], ["attack.mp4"])
            self.assertEqual(summary["median_real_quantiles"]["genuine"]["p50"], 0.96)
            self.assertEqual([p["bpcer"]["rate"]
                              for p in summary["real_threshold_sensitivity_with_no_face"]],
                             [0.0, 1.0, 1.0, 1.0])

    def test_resume_rejects_wrong_label_and_duplicate(self):
        entries = [(Path("a.mp4"), 0)]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for content, expected in [
                ("a.mp4,1,30,0,,NO_FACE,FP\n", "Unexpected filename or label"),
                ("a.mp4,0,30,0,,NO_FACE,TP\n" * 2, "Duplicate video"),
            ]:
                with self.subTest(expected=expected):
                    (out / "per_video.csv").write_text(
                        ",".join(zalo.LEGACY_CSV_FIELDS) + "\n" + content, encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ValueError, expected):
                        zalo.run_evaluation(entries, out, resume=True)

    def test_unreadable_is_recorded_without_becoming_no_face(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            with patch.object(zalo, "score_video",
                              side_effect=zalo.VideoDecodeError("Cannot open video")):
                zalo.run_evaluation([(Path("a.mp4"), 0)], out, Mock())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["unreadable_videos"], {"a.mp4": "Cannot open video"})
            self.assertEqual(summary["without_no_face"]["decisions"]["NO_FACE"], 0)
            self.assertEqual(summary["without_no_face"]["confusion"]["TP"], 1)


if __name__ == "__main__":
    unittest.main()
