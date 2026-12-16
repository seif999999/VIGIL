"""Runner wiring of attempt telemetry (CSV + Webots events), no camera/models."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from attempt_logger import AttemptLogger
from attempt_telemetry import AttemptTelemetry
from live_research_e2e_auth import (
    AttemptState,
    _apply_pad_route,
    _reset_attempt,
    build_arg_parser,
    main,
)
from research_e2e_decision import E2EDecision, E2EPhase
from research_e2e_pad import FrozenPadWindowBuffer
from test_webots_decision_sender import FakeSender


def _fill_match(attempt: AttemptState, name: str) -> None:
    attempt.distances_in_window = [(2.58, name)] * 5
    attempt.facenet_eval_diags = [
        {"frame_seq": i + 1, "l2": 2.58, "cand": name} for i in range(5)
    ]
    attempt.frame_seq = 5


class RunnerTelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.sender = FakeSender()
        self.tele = AttemptTelemetry(
            mode="challenge",
            c1_steps=2,
            label="REAL",
            sender=self.sender,
            logger=AttemptLogger(self._td.name),
        )
        self.attempt = AttemptState()
        self.attempt.telemetry = self.tele
        self.buf = FrozenPadWindowBuffer()
        self.tele.start(self.attempt)

    def _rows(self) -> list[dict]:
        out: list[dict] = []
        for p in sorted(Path(self._td.name).glob("attempts_*.csv")):
            with p.open(newline="", encoding="utf-8") as f:
                out.extend(csv.DictReader(f))
        return out

    def test_direct_accept_logged_once_with_events(self) -> None:
        _fill_match(self.attempt, "Seif")
        _apply_pad_route(self.attempt, self.buf, "REAL", 0.97, n_valid=5, n_frames=5)
        self.assertEqual(self.attempt.phase, E2EPhase.ACCEPT)
        self.tele.ensure_finished(self.attempt)  # terminal-phase safety net
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["final_decision"], "ACCEPT")
        self.assertEqual(rows[0]["windows"], "1")
        self.assertEqual(rows[0]["scenario_label"], "REAL")
        names = [e for e, _ in self.sender.events]
        self.assertEqual(names, ["attempt_start", "decision", "attempt_end"])

    def test_spoof_deny_row_has_spoof_kind(self) -> None:
        _fill_match(self.attempt, "Seif")
        _apply_pad_route(self.attempt, self.buf, "SPOOF", 0.1, n_valid=5, n_frames=5)
        self.assertEqual(self._rows()[0]["deny_kind"], "spoof")

    def test_invalid_window_is_retry_not_final(self) -> None:
        _apply_pad_route(self.attempt, self.buf, "INVALID", None, n_valid=1, n_frames=3)
        self.assertEqual(self._rows(), [])  # RETRY is not a finished attempt
        dec = [f for e, f in self.sender.events if e == "decision"]
        self.assertEqual(dec[0]["decision"], "RETRY")
        self.assertFalse(dec[0]["final"])
        self.assertEqual(self.tele.retries, 1)

    def test_identity_changed_after_c1_logged_as_unknown_identity(self) -> None:
        self.attempt.post_challenge1 = True
        self.attempt.expected_identity = "Seif"
        _fill_match(self.attempt, "Friend2")
        _apply_pad_route(self.attempt, self.buf, "REAL", 0.97, n_valid=5, n_frames=5)
        r = self._rows()[0]
        self.assertEqual(r["final_decision"], "DENY")
        self.assertEqual(r["reason"], "identity_changed_after_c1")
        self.assertEqual(r["deny_kind"], "unknown_identity")

    def test_reset_mid_attempt_logs_incomplete_and_starts_new(self) -> None:
        _apply_pad_route(self.attempt, self.buf, "INVALID", None, n_valid=1, n_frames=3)
        _reset_attempt(self.attempt, self.buf)
        rows = self._rows()
        self.assertEqual(rows[0]["final_decision"], "INCOMPLETE")
        self.assertEqual(rows[0]["retries"], "1")
        starts = [f for e, f in self.sender.events if e == "attempt_start"]
        self.assertEqual(len(starts), 2)
        self.assertNotEqual(starts[0]["attempt_id"], starts[1]["attempt_id"])
        self.assertEqual(self.tele.retries, 0)  # per-attempt counters reset

    def test_reset_after_finished_attempt_adds_no_extra_row(self) -> None:
        _fill_match(self.attempt, "Seif")
        _apply_pad_route(self.attempt, self.buf, "REAL", 0.97, n_valid=5, n_frames=5)
        _reset_attempt(self.attempt, self.buf)
        self.assertEqual(len(self._rows()), 1)


class CliTests(unittest.TestCase):
    def test_defaults_are_off_and_challenge(self) -> None:
        a = build_arg_parser().parse_args([])
        self.assertIsNone(a.webots_host)
        self.assertEqual(a.webots_port, 5020)
        self.assertEqual(a.mode, "challenge")
        self.assertEqual(a.label, "")

    def test_flags_parse(self) -> None:
        a = build_arg_parser().parse_args(
            ["--webots-host", "127.0.0.1", "--webots-port", "6000", "--label", "print"]
        )
        self.assertEqual((a.webots_host, a.webots_port, a.label), ("127.0.0.1", 6000, "PRINT"))
        b = build_arg_parser().parse_args(["--profile"])
        self.assertTrue(b.profile)
        c = build_arg_parser().parse_args(["--mode", "active"])
        self.assertEqual(c.mode, "active")

    def test_passive_mode_parses(self) -> None:
        a = build_arg_parser().parse_args(["--mode", "passive"])
        self.assertEqual(a.mode, "passive")


class PassiveRunnerTelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.sender = FakeSender()
        self.tele = AttemptTelemetry(
            mode="passive",
            c1_steps=None,
            label="REAL",
            sender=self.sender,
            logger=AttemptLogger(self._td.name),
        )
        self.attempt = AttemptState(auth_mode="passive")
        self.attempt.telemetry = self.tele
        self.buf = FrozenPadWindowBuffer()
        self.tele.start(self.attempt)

    def _rows(self) -> list[dict]:
        out: list[dict] = []
        for p in sorted(Path(self._td.name).glob("attempts_*.csv")):
            with p.open(newline="", encoding="utf-8") as f:
                out.extend(csv.DictReader(f))
        return out

    def test_uncertain_match_denies_with_minimal_webots_events(self) -> None:
        self.attempt.distances_in_window = [(5.0, "Seif")] * 5
        self.attempt.facenet_eval_diags = [
            {"frame_seq": i + 1, "l2": 5.0, "cand": "Seif"} for i in range(5)
        ]
        self.attempt.frame_seq = 5
        _apply_pad_route(
            self.attempt, self.buf, "UNCERTAIN", 0.88, n_valid=5, n_frames=5
        )
        self.assertEqual(self.attempt.phase, E2EPhase.DENY)
        self.assertEqual(self.attempt.last_reason, "passive_pad_uncertain")
        row = self._rows()[0]
        self.assertEqual(row["mode"], "passive")
        self.assertEqual(row["deny_kind"], "uncertain")
        self.assertEqual(row["c1_steps"], "")
        names = [e for e, _ in self.sender.events]
        self.assertEqual(names, ["attempt_start", "decision", "attempt_end"])
        self.assertTrue(self.sender.events[1][1]["final"])

    def test_challenge_mode_unchanged_invalid_retry(self) -> None:
        sender = FakeSender()
        tele = AttemptTelemetry(
            mode="challenge",
            c1_steps=2,
            sender=sender,
            logger=AttemptLogger(self._td.name),
        )
        attempt = AttemptState(auth_mode="challenge")
        attempt.telemetry = tele
        buf = FrozenPadWindowBuffer()
        tele.start(attempt)
        _apply_pad_route(attempt, buf, "INVALID", None, n_valid=1, n_frames=3)
        self.assertEqual(attempt.last_decision, E2EDecision.PENDING)
        dec = [f for e, f in sender.events if e == "decision"]
        self.assertEqual(dec[0]["decision"], "RETRY")


class DisableRulesCliTests(unittest.TestCase):
    def test_disable_rules_parsed_on_parser(self) -> None:
        args = build_arg_parser().parse_args(["--disable-rules", "T004,T019"])
        self.assertEqual(getattr(args, "disable_rules"), "T004,T019")


if __name__ == "__main__":
    unittest.main()


class NoDuplicateSessionRow1214Tests(unittest.TestCase):
    """12-14: reset path flushed INCOMPLETE then tele.abandon() wrote the row again."""

    def test_telemetry_skips_row_already_written(self):
        from types import SimpleNamespace
        from attempt_telemetry import AttemptTelemetry
        writes = []
        logger = SimpleNamespace(write_attempt=lambda *a, **k: writes.append(k))
        att = SimpleNamespace(defer_session_jsonl=False, session_logger=logger,
                              session_id="s1", session_row_written_for="s1",
                              identity=None, timeout_count=0, c1_step_results=None)
        tele = AttemptTelemetry.__new__(AttemptTelemetry)
        tele._clock = lambda: 0.0; tele._t0 = 0.0; tele.mode = "random"; tele.retries = 0
        tele._write_session_jsonl(att, "INCOMPLETE", "key_reset", 1.0)
        self.assertEqual(writes, [])
        att.session_row_written_for = "older"
        tele._write_session_jsonl(att, "INCOMPLETE", "key_reset", 1.0)
        self.assertEqual(len(writes), 1)
