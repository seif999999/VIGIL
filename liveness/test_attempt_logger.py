"""Unit tests for the per-attempt CSV logger."""

from __future__ import annotations

import argparse
import csv
import tempfile
import unittest
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from attempt_logger import (
    COLUMNS,
    DENY_CHALLENGE_FAIL,
    DENY_NO_FACE,
    DENY_OTHER,
    DENY_SPOOF,
    DENY_UNCERTAIN,
    DENY_UNKNOWN_IDENTITY,
    AttemptLogger,
    AttemptRecord,
    add_cli_args,
    classify_deny_kind,
    record_from_attempt,
    validate_label,
)


class _E(Enum):
    DENY = "DENY"
    ACCEPT = "ACCEPT"
    MATCH = "MATCH"
    LOOK_LEFT = "LOOK_LEFT"
    LOOK_RIGHT = "LOOK_RIGHT"


def _attempt(**kw):
    ident = SimpleNamespace(
        state=_E.MATCH, best_identity="seif", decision_distance=7.23456
    )
    base = dict(
        attempt_id="2026-10-30T10:00:00Z",
        last_decision=_E.ACCEPT,
        last_reason="joint_confident_real_and_match",
        pad_state="REAL",
        pad_median=0.97123,
        identity=ident,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class ClassifyDenyKindTests(unittest.TestCase):
    def test_spoof(self) -> None:
        self.assertEqual(classify_deny_kind("DENY", "pad_spoof"), DENY_SPOOF)
        self.assertEqual(classify_deny_kind("DENY", "challenge1_spoof"), DENY_SPOOF)

    def test_unknown_identity(self) -> None:
        self.assertEqual(
            classify_deny_kind("DENY", "unknown_identity"), DENY_UNKNOWN_IDENTITY
        )

    def test_identity_changed_after_c1_is_unknown_identity(self) -> None:
        self.assertEqual(
            classify_deny_kind("DENY", "identity_changed_after_c1"),
            DENY_UNKNOWN_IDENTITY,
        )

    def test_no_face_is_not_spoof(self) -> None:
        for r in ("pad_invalid_retries_exhausted", "pad_error_retries_exhausted"):
            self.assertEqual(classify_deny_kind("DENY", r), DENY_NO_FACE)
            self.assertNotEqual(classify_deny_kind("DENY", r), DENY_SPOOF)

    def test_challenge_fail(self) -> None:
        self.assertEqual(
            classify_deny_kind("DENY", "challenge1_failed:TIMEOUT"),
            DENY_CHALLENGE_FAIL,
        )
        self.assertEqual(
            classify_deny_kind(
                "CHALLENGE2_UNAVAILABLE",
                "challenge_2_not_implemented_after_c1_still_uncertain",
            ),
            DENY_CHALLENGE_FAIL,
        )

    def test_uncertain_passive_pad(self) -> None:
        self.assertEqual(
            classify_deny_kind("DENY", "passive_pad_uncertain"), DENY_UNCERTAIN
        )

    def test_no_face_reason(self) -> None:
        self.assertEqual(classify_deny_kind("DENY", "no_face"), DENY_NO_FACE)

    def test_other(self) -> None:
        for r in (
            "identity_unavailable",
            "pose_recenter_timeout",
            "challenge1_cancelled",
        ):
            self.assertEqual(classify_deny_kind("DENY", r), DENY_OTHER, r)

    def test_non_deny_is_blank(self) -> None:
        self.assertEqual(classify_deny_kind("ACCEPT", "pad_spoof"), "")
        self.assertEqual(classify_deny_kind("INCOMPLETE", "reset"), "")
        self.assertEqual(classify_deny_kind("RETRY", "pad_invalid_retry"), "")


class LabelTests(unittest.TestCase):
    def test_valid_and_case_insensitive(self) -> None:
        self.assertEqual(validate_label("real"), "REAL")
        self.assertEqual(validate_label("moving_print"), "MOVING_PRINT")
        self.assertEqual(validate_label(None), "")

    def test_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            validate_label("cat")

    def test_cli_args(self) -> None:
        p = argparse.ArgumentParser()
        add_cli_args(p)
        ns = p.parse_args(["--label", "print"])
        self.assertEqual(ns.label, "PRINT")
        self.assertEqual(p.parse_args([]).label, "")
        with self.assertRaises(SystemExit):
            p.parse_args(["--label", "bogus"])


class RecordFromAttemptTests(unittest.TestCase):
    def test_accept_row(self) -> None:
        rec = record_from_attempt(
            _attempt(),
            mode="challenge",
            c1_steps=2,
            windows=1,
            duration_s=6.2345,
            webots_connected=True,
            scenario_label="REAL",
        )
        self.assertEqual(rec.final_decision, "ACCEPT")
        self.assertEqual(rec.deny_kind, "")
        self.assertEqual(rec.identity_state, "MATCH")
        self.assertEqual(rec.matched_id, "seif")
        self.assertEqual(rec.decision_L2, 7.2346)
        self.assertEqual(rec.pad_median, 0.9712)
        self.assertEqual(rec.duration_s, 6.23)
        self.assertEqual(rec.c1_steps, 2)
        self.assertIs(rec.webots_connected, True)

    def test_c1_sequence_joined(self) -> None:
        rec = record_from_attempt(
            _attempt(),
            mode="challenge",
            c1_steps=2,
            c1_sequence=(_E.LOOK_LEFT, _E.LOOK_RIGHT),
            c1_result="PASS",
        )
        self.assertEqual(rec.c1_sequence, "LOOK_LEFT>LOOK_RIGHT")
        self.assertEqual(rec.c1_result, "PASS")

    def test_deny_no_identity_and_placeholder_pad(self) -> None:
        a = _attempt(
            last_decision=_E.DENY,
            last_reason="pad_invalid_retries_exhausted",
            pad_state="—",
            pad_median=None,
            identity=None,
        )
        rec = record_from_attempt(a, mode="passive", c1_steps=None)
        self.assertEqual(rec.deny_kind, DENY_NO_FACE)
        self.assertEqual(rec.pad_state, "")
        self.assertEqual(rec.pad_median, "")
        self.assertEqual(rec.identity_state, "")
        self.assertEqual(rec.matched_id, "")
        self.assertEqual(rec.c1_steps, "")

    def test_overrides_for_incomplete(self) -> None:
        rec = record_from_attempt(
            _attempt(last_decision=_E.DENY),
            mode="challenge",
            c1_steps=2,
            final_decision="INCOMPLETE",
            reason="reset",
        )
        self.assertEqual(rec.final_decision, "INCOMPLETE")
        self.assertEqual(rec.deny_kind, "")


class AttemptLoggerTests(unittest.TestCase):
    def test_header_once_and_append(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lg = AttemptLogger(td)
            when = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)
            p1 = lg.write(AttemptRecord(attempt_id="a1", mode="challenge"), when=when)
            p2 = lg.write(AttemptRecord(attempt_id="a2", mode="passive"), when=when)
            self.assertEqual(p1, p2)
            self.assertEqual(p1.name, "attempts_20261030.csv")
            with p1.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(tuple(rows[0]), COLUMNS)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1][COLUMNS.index("attempt_id")], "a1")
            self.assertEqual(rows[2][COLUMNS.index("mode")], "passive")

    def test_header_mismatch_writes_to_suffixed_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lg = AttemptLogger(Path(td))
            when = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)
            old = lg.path_for(when)
            old.write_text("timestamp,attempt_id\nt,old\n", encoding="utf-8")
            p1 = lg.write(AttemptRecord(attempt_id="n1"), when=when)
            p2 = lg.write(AttemptRecord(attempt_id="n2"), when=when)
            self.assertEqual(p1.name, "attempts_20261030_2.csv")
            self.assertEqual(p2, p1)
            self.assertEqual(
                old.read_text(encoding="utf-8"), "timestamp,attempt_id\nt,old\n"
            )
            with p1.open(newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(tuple(rows[0]), COLUMNS)
            self.assertEqual(len(rows), 3)

    def test_pre_post_c1_pad_median_columns(self) -> None:
        a = SimpleNamespace(
            attempt_id="x", pad_median=0.87654, pre_c1_pad_median=0.91234,
            post_challenge1=True,
        )
        rec = record_from_attempt(a, mode="challenge", c1_steps=1)
        self.assertEqual(rec.pre_c1_pad_median, 0.9123)
        self.assertEqual(rec.post_c1_pad_median, 0.8765)
        b = SimpleNamespace(attempt_id="y", pad_median=0.9, post_challenge1=False)
        rec = record_from_attempt(b, mode="challenge", c1_steps=1)
        self.assertEqual(rec.pre_c1_pad_median, "")
        self.assertEqual(rec.post_c1_pad_median, "")

    def test_columns_match_spec(self) -> None:
        self.assertEqual(
            COLUMNS[:22],
            (
                "timestamp", "attempt_id", "mode", "c1_steps", "final_decision",
                "deny_kind", "reason", "windows", "pad_state", "pad_median",
                "identity_state", "matched_id", "decision_L2", "c1_sequence",
                "c1_result", "retries", "duration_s", "webots_connected",
                "scenario_label", "pre_c1_pad_median", "pre_c1_hard_deny_reason",
                "post_c1_pad_median",
            ),
        )
        from c2_voice import C2_LOG_DEFAULTS
        self.assertEqual(set(COLUMNS[22:]), {'c1_trigger_reasons', 'c2_trigger_reasons', 'pad_backend',
                                                 'pad_hypoc_median', 'pad_hypoc_threshold', *C2_LOG_DEFAULTS})
        self.assertEqual(len(COLUMNS), len(set(COLUMNS)))

    def test_creates_dir_and_fills_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lg = AttemptLogger(Path(td) / "nested" / "logs")
            path = lg.write(AttemptRecord(attempt_id="x"))
            with path.open(newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            self.assertTrue(row["timestamp"])

    def test_reason_with_comma_and_unicode_roundtrips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lg = AttemptLogger(td)
            path = lg.write(AttemptRecord(reason='a,b "c" — d'))
            with path.open(newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["reason"], 'a,b "c" — d')


if __name__ == "__main__":
    unittest.main()
