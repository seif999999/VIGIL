"""Research session binding, reset audit, and session JSONL (no camera)."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from challenge1_pose import HeadDirection
from live_research_e2e_auth import (
    AttemptState,
    _flush_session_jsonl,
    _init_attempt_session,
    _mark_session_final_decision,
    _plan_c1_instructions_for_attempt,
    _reset_attempt,
    parse_research_auth_mode,
)
from research_e2e_decision import E2EDecision
from research_e2e_challenge1 import (
    RESEARCH_C1_DIRECTIONS,
    fixed_instruction_sequence_research,
)
from research_e2e_pad import FrozenPadWindowBuffer
from session_research_log import (
    REASON_STALE_C1,
    SESSION_RECORD_KEYS,
    SessionJsonlLogger,
    SessionResearchLabels,
    build_session_attempt_record,
    c1_result_is_stale,
    labels_from_args,
    make_reset_event,
    new_session_id,
    plan_random_c1_instructions,
)


class SessionIdTests(unittest.TestCase):
    def test_new_session_id_is_hex(self) -> None:
        sid = new_session_id()
        self.assertEqual(len(sid), 32)
        int(sid, 16)

    def test_unique_per_reset(self) -> None:
        buf = FrozenPadWindowBuffer()
        attempt = AttemptState(auth_mode="random", c1_always=True, c1_steps=1)
        _init_attempt_session(attempt)
        first = attempt.session_id
        _reset_attempt(attempt, buf, reason="key_reset")
        second = attempt.session_id
        self.assertNotEqual(first, second)


class C1PlanBindingTests(unittest.TestCase):
    def test_random_plan_bound_to_session_and_left_right_only(self) -> None:
        attempt = AttemptState(auth_mode="random", c1_always=True, c1_steps=1)
        _init_attempt_session(attempt)
        _plan_c1_instructions_for_attempt(attempt)
        self.assertEqual(attempt.c1_plan_session_id, attempt.session_id)
        self.assertIsNotNone(attempt.c1_planned_instructions)
        assert attempt.c1_planned_instructions is not None
        self.assertEqual(len(attempt.c1_planned_instructions), 1)
        self.assertIn(attempt.c1_planned_instructions[0], RESEARCH_C1_DIRECTIONS)
        for _ in range(30):
            attempt.session_id = new_session_id()
            _plan_c1_instructions_for_attempt(attempt)
            seq = attempt.c1_planned_instructions
            assert seq is not None
            self.assertIn(seq[0], (HeadDirection.LOOK_LEFT, HeadDirection.LOOK_RIGHT))

    def test_fixed_sequence_is_deterministic(self) -> None:
        self.assertEqual(fixed_instruction_sequence_research(1), (HeadDirection.LOOK_LEFT,))
        attempt = AttemptState(auth_mode="fixed", c1_always=True, c1_steps=2)
        _init_attempt_session(attempt)
        _plan_c1_instructions_for_attempt(attempt)
        self.assertEqual(
            attempt.c1_planned_instructions,
            (HeadDirection.LOOK_LEFT, HeadDirection.LOOK_RIGHT),
        )

    def test_random_uses_distinct_session_plan(self) -> None:
        seq = plan_random_c1_instructions(1)
        self.assertIn(seq[0], RESEARCH_C1_DIRECTIONS)


class StaleC1Tests(unittest.TestCase):
    def test_stale_binding_detected(self) -> None:
        self.assertTrue(
            c1_result_is_stale(
                binding_session_id="aaa",
                current_session_id="bbb",
            )
        )

    def test_stale_maps_to_deny_reason_constant(self) -> None:
        self.assertEqual(REASON_STALE_C1, "stale_challenge_response")


class ResetAuditTests(unittest.TestCase):
    def test_reset_event_recorded_with_reason(self) -> None:
        buf = FrozenPadWindowBuffer()
        attempt = AttemptState(auth_mode="challenge")
        _init_attempt_session(attempt)
        old = attempt.session_id
        attempt.session_reset_events.clear()
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            attempt.session_logger = SessionJsonlLogger(
                log_dir,
                interaction_mode="generic",
                labels=SessionResearchLabels(),
            )
            _reset_attempt(attempt, buf, reason="key_reset")
            self.assertNotEqual(attempt.session_id, old)
            files = list(log_dir.glob("sessions_*.jsonl"))
            self.assertEqual(len(files), 1)
            row = json.loads(files[0].read_text(encoding="utf-8").strip())
        self.assertEqual(len(row["reset_events"]), 1)
        self.assertEqual(row["reset_events"][0]["reason"], "key_reset")
        self.assertEqual(row["reset_events"][0]["old_session_id"], old)


class SessionJsonlSchemaTests(unittest.TestCase):
    def test_deferred_flush_sets_time_to_decision_ms(self) -> None:
        attempt = AttemptState(auth_mode="challenge")
        _init_attempt_session(attempt)
        attempt.session_start_perf = time.perf_counter() - 0.08
        attempt.last_decision = E2EDecision.DENY
        attempt.last_reason = "identity_unavailable"
        _mark_session_final_decision(attempt)
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            attempt.session_logger = SessionJsonlLogger(
                log_dir,
                interaction_mode="generic",
                labels=SessionResearchLabels(),
            )
            _flush_session_jsonl(
                attempt,
                final_decision="DENY",
                reason="identity_unavailable",
            )
            row = json.loads(
                next(log_dir.glob("sessions_*.jsonl")).read_text(encoding="utf-8").strip()
            )
        self.assertNotEqual(row["time_to_decision_ms"], "")
        self.assertGreaterEqual(float(row["time_to_decision_ms"]), 50.0)

    def test_row_has_all_keys_and_label_values(self) -> None:
        attempt = AttemptState(auth_mode="fixed", interaction_mode="personalised")
        _init_attempt_session(attempt)
        attempt.c1_planned_instructions = (HeadDirection.LOOK_LEFT,)
        attempt.c1_plan_session_id = attempt.session_id
        labels = SessionResearchLabels(
            scenario_label="REAL",
            participant="p1",
            attack_type="print",
            device="webcam",
            lighting="office",
            distance="arm",
            occlusion="none",
        )
        row = build_session_attempt_record(
            attempt,
            mode="fixed",
            interaction_mode="personalised",
            labels=labels,
            final_decision="ACCEPT",
            reason="joint_confident_real_and_match",
            retries=1,
            timeouts=0,
            c1_step_results=[
                {
                    "instruction": "LOOK_LEFT",
                    "outcome": "pass",
                    "fail_reason": "NONE",
                    "duration_ms": 100.0,
                }
            ],
        )
        for key in SESSION_RECORD_KEYS:
            self.assertIn(key, row)
        self.assertEqual(row["labels"]["participant"], "p1")
        self.assertEqual(row["labels"]["attack_type"], "print")
        self.assertEqual(row["labels"]["scenario_label"], "REAL")
        self.assertEqual(row["interaction_mode"], "personalised")

    def test_labels_from_args(self) -> None:
        args = SimpleNamespace(
            label="REAL",
            participant="x",
            attack_type="none",
            device="",
            lighting="",
            distance="",
            occlusion="",
        )
        labels = labels_from_args(args)
        self.assertEqual(labels.participant, "x")


class PassiveModeTests(unittest.TestCase):
    def test_passive_never_plans_c1(self) -> None:
        attempt = AttemptState(auth_mode="passive", c1_always=False)
        _init_attempt_session(attempt)
        _plan_c1_instructions_for_attempt(attempt)
        self.assertIsNone(attempt.c1_planned_instructions)

    def test_parse_passive_mode(self) -> None:
        mode, c1_always, is_passive = parse_research_auth_mode("passive")
        self.assertEqual(mode, "passive")
        self.assertFalse(c1_always)
        self.assertTrue(is_passive)


class DefaultSessionLoggerTests(unittest.TestCase):
    def test_missing_attempt_log_dir_returns_no_logger(self) -> None:
        from session_research_log import default_session_logger_from_args

        self.assertIsNone(default_session_logger_from_args(SimpleNamespace(label="")))


class MakeResetEventTests(unittest.TestCase):
    def test_shape(self) -> None:
        evt = make_reset_event(
            reason="enroll",
            old_session_id="old",
            new_session_id="new",
        )
        self.assertEqual(evt["reason"], "enroll")
        self.assertIn("timestamp", evt)


if __name__ == "__main__":
    unittest.main()