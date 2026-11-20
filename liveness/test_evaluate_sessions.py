"""Tests for evaluate_sessions metrics and I/O."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluate_sessions import (
    compute_condition_metrics,
    filter_rows,
    load_session_rows,
    resolve_input_paths,
    wilson_interval,
    evaluate,
    metrics_to_csv_rows,
)


def _row(
    *,
    mode: str = "fixed",
    attack_type: str = "none",
    final_decision: str = "ACCEPT",
    reason: str = "joint_confident_real_and_match",
    interaction_mode: str = "generic",
    participant: str = "p1",
    total_ms: float | str = 1000.0,
    time_to_decision_ms: float | str = 800.0,
    c1_ms: float | str = 200.0,
    retries: int = 0,
    timeouts: int = 0,
) -> dict:
    return {
        "mode": mode,
        "interaction_mode": interaction_mode,
        "final_decision": final_decision,
        "reason": reason,
        "total_ms": total_ms,
        "time_to_decision_ms": time_to_decision_ms,
        "c1_ms": c1_ms,
        "retries": retries,
        "timeouts": timeouts,
        "labels": {
            "attack_type": attack_type,
            "participant": participant,
        },
    }


class WilsonIntervalTests(unittest.TestCase):
    def test_zero_denominator_is_blank(self) -> None:
        rate, lo, hi = wilson_interval(0, 0)
        self.assertIsNone(rate)
        self.assertIsNone(lo)
        self.assertIsNone(hi)

    def test_zero_of_ten(self) -> None:
        rate, lo, hi = wilson_interval(0, 10)
        assert rate is not None and lo is not None and hi is not None
        self.assertEqual(rate, 0.0)
        self.assertAlmostEqual(lo, 0.0, places=6)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 0.30)

    def test_ten_of_ten(self) -> None:
        rate, lo, hi = wilson_interval(10, 10)
        assert rate is not None and lo is not None and hi is not None
        self.assertEqual(rate, 1.0)
        self.assertLess(lo, 1.0)
        self.assertGreater(lo, 0.70)
        self.assertAlmostEqual(hi, 1.0, places=6)


class LoadAndFilterTests(unittest.TestCase):
    def test_skip_bad_lines_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sessions_test.jsonl"
            path.write_text(
                json.dumps(_row()) + "\nnot-json\n" + json.dumps(_row(attack_type="print")) + "\n",
                encoding="utf-8",
            )
            rows, bad = load_session_rows([path])
        self.assertEqual(bad, 1)
        self.assertEqual(len(rows), 2)

    def test_interaction_and_participant_filters(self) -> None:
        rows = [
            _row(interaction_mode="generic", participant="a"),
            _row(interaction_mode="personalised", participant="a"),
            _row(interaction_mode="generic", participant="b"),
        ]
        out = filter_rows(rows, interaction_mode="generic", participant="a")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["labels"]["participant"], "a")


class MetricsTests(unittest.TestCase):
    def test_full_metric_bundle(self) -> None:
        rows = [
            _row(final_decision="INCOMPLETE", attack_type="none", reason="shutdown"),
            _row(attack_type="none", final_decision="ACCEPT", total_ms=100.0, time_to_decision_ms=80.0, c1_ms=20.0, retries=1, timeouts=0),
            _row(attack_type="none", final_decision="ACCEPT", total_ms=300.0, time_to_decision_ms="", c1_ms=50.0, retries=3, timeouts=1),
            _row(
                attack_type="none",
                final_decision="DENY",
                reason="pad_spoof",
                total_ms="",
                time_to_decision_ms="",
                c1_ms="",
                retries=2,
                timeouts=0,
            ),
            _row(attack_type="print", final_decision="ACCEPT", reason="wrong_accept"),
            _row(attack_type="print", final_decision="DENY", reason="pad_spoof"),
            _row(attack_type="unenrolled", final_decision="ACCEPT", reason="unknown_identity"),
            _row(attack_type="unenrolled", final_decision="DENY", reason="no_face"),
        ]
        m = compute_condition_metrics(rows)

        self.assertEqual(m["n_total"], 8)
        self.assertEqual(m["n_incomplete"], 1)
        self.assertEqual(m["n_complete"], 7)
        self.assertEqual(m["counts"]["none"], 3)
        self.assertEqual(m["counts"]["print"], 2)
        self.assertEqual(m["counts"]["unenrolled"], 2)

        self.assertEqual(m["apcer"]["replay"]["denominator"], 0)
        self.assertIsNone(m["apcer"]["replay"]["rate"])
        self.assertEqual(m["apcer"]["print"]["numerator"], 1)
        self.assertEqual(m["apcer"]["print"]["denominator"], 2)
        self.assertAlmostEqual(m["apcer"]["print"]["rate"], 0.5)

        self.assertEqual(m["apcer_max"]["type"], "print")
        self.assertAlmostEqual(m["apcer_max"]["rate"], 0.5)

        self.assertEqual(m["bpcer"]["numerator"], 1)
        self.assertEqual(m["bpcer"]["denominator"], 3)
        self.assertAlmostEqual(m["bpcer"]["rate"], 1.0 / 3.0)

        expected_acer = (0.5 + 1.0 / 3.0) / 2.0
        assert m["acer"]["rate"] is not None
        self.assertAlmostEqual(m["acer"]["rate"], expected_acer)

        self.assertEqual(m["impostor_accept_rate"]["numerator"], 1)
        self.assertEqual(m["impostor_accept_rate"]["denominator"], 2)

        self.assertEqual(m["e2e_attack_accept_rate"]["numerator"], 2)
        self.assertEqual(m["e2e_attack_accept_rate"]["denominator"], 4)

        self.assertEqual(m["completion_rate"]["numerator"], 7)
        self.assertEqual(m["completion_rate"]["denominator"], 8)

        bt = m["bona_fide_timing"]
        self.assertAlmostEqual(bt["total_ms_mean"], 200.0)
        self.assertAlmostEqual(bt["total_ms_median"], 200.0)
        self.assertAlmostEqual(bt["time_to_decision_ms_mean"], 80.0)
        self.assertAlmostEqual(bt["time_to_decision_ms_median"], 80.0)
        self.assertAlmostEqual(bt["c1_ms_mean"], 35.0)
        self.assertAlmostEqual(bt["retries_mean"], 2.0)
        self.assertAlmostEqual(bt["timeouts_mean"], 1.0 / 3.0)
        self.assertEqual(bt["timeout_session_rate"]["numerator"], 1)
        self.assertEqual(bt["timeout_session_rate"]["denominator"], 3)

        self.assertEqual(m["reason_counts"]["joint_confident_real_and_match"], 2)
        self.assertEqual(m["reason_counts"]["pad_spoof"], 2)
        self.assertEqual(m["reason_counts"]["wrong_accept"], 1)

    def test_incomplete_excluded_from_attack_rates(self) -> None:
        rows = [
            _row(attack_type="print", final_decision="INCOMPLETE"),
            _row(attack_type="print", final_decision="DENY"),
        ]
        m = compute_condition_metrics(rows)
        self.assertEqual(m["apcer"]["print"]["denominator"], 1)
        self.assertEqual(m["apcer"]["print"]["numerator"], 0)

    def test_bona_fide_empty_timing(self) -> None:
        rows = [_row(attack_type="print", final_decision="DENY")]
        m = compute_condition_metrics(rows)
        bt = m["bona_fide_timing"]
        self.assertIsNone(bt["total_ms_mean"])
        self.assertIsNone(bt["total_ms_median"])


class EvaluateIntegrationTests(unittest.TestCase):
    def test_evaluate_writes_csv_and_multiple_modes(self) -> None:
        rows = [
            _row(mode="passive", attack_type="none"),
            _row(mode="fixed", attack_type="print", final_decision="DENY"),
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.csv"
            metrics = evaluate(rows, out_path=out, print_tables=False)
            self.assertIn("passive", metrics)
            self.assertIn("fixed", metrics)
            text = out.read_text(encoding="utf-8")
            self.assertIn("condition", text)
            self.assertIn("apcer", text)

    def test_end_to_end_jsonl_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sessions_20260101.jsonl"
            lines = [
                json.dumps(_row(mode="challenge", interaction_mode="personalised", participant="z")),
                "broken",
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            loaded, bad = load_session_rows([path])
            self.assertEqual(bad, 1)
            filtered = filter_rows(loaded, interaction_mode="personalised", participant="z")
            self.assertEqual(len(filtered), 1)
            m = compute_condition_metrics(filtered)
            self.assertEqual(m["n_total"], 1)

    def test_csv_row_rate_fields_blank_when_denominator_zero(self) -> None:
        m = compute_condition_metrics([_row(attack_type="none")])
        csv_rows = metrics_to_csv_rows("fixed", m)
        replay = [r for r in csv_rows if r["metric"] == "apcer" and r["subgroup"] == "replay"][0]
        self.assertEqual(replay["value"], "")
        self.assertEqual(replay["denominator"], "0")


class ResolvePathsTests(unittest.TestCase):
    def test_explicit_files_override_glob(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "one.jsonl"
            p.write_text("{}", encoding="utf-8")
            paths = resolve_input_paths(files=[str(p)], default_glob="nope/*.jsonl")
        self.assertEqual(paths, [p])


if __name__ == "__main__":
    unittest.main()