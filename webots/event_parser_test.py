"""Unit tests for the Webots-free event parser / state machine (no Webots needed)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "controllers" / "vigil_robot_listener"))
sys.path.insert(0, str(HERE.parent / "liveness"))  # stdlib-only real sender

from event_parser import (  # noqa: E402
    COL_ACCEPT,
    COL_CHALLENGE,
    COL_CHECKING,
    COL_DENY,
    COL_IDLE,
    COL_RETRY,
    RETRY_DISPLAY_S,
    LineBuffer,
    idle_state,
    parse_line,
    reduce,
    tick,
)


def ev(name: str, **kw) -> dict:
    return {"v": 1, "seq": 1, "ts": "t", "event": name, "attempt_id": "a1", **kw}


def text(state) -> str:
    return " / ".join("".join(s.text for s in line) for line in state.lines)


class LineBufferTests(unittest.TestCase):
    def test_complete_lines(self) -> None:
        lb = LineBuffer()
        self.assertEqual(lb.feed(b'{"a":1}\n{"b":2}\n'), ['{"a":1}', '{"b":2}'])

    def test_partial_line_across_reads(self) -> None:
        lb = LineBuffer()
        self.assertEqual(lb.feed(b'{"event":"att'), [])
        self.assertEqual(lb.feed(b'empt_start"}'), [])
        self.assertEqual(lb.feed(b"\n"), ['{"event":"attempt_start"}'])

    def test_split_utf8_character(self) -> None:
        lb = LineBuffer()
        raw = '{"r":"—"}\n'.encode("utf-8")
        cut = raw.index(b"\xe2") + 1
        self.assertEqual(lb.feed(raw[:cut]), [])
        self.assertEqual(lb.feed(raw[cut:]), ['{"r":"—"}'])

    def test_blank_lines_skipped_and_crlf_tolerated(self) -> None:
        lb = LineBuffer()
        out = lb.feed(b'\n\n{"a":1}\r\n')
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].strip(), '{"a":1}')
        self.assertEqual(parse_line(out[0]).error, "missing 'event' string")  # parsed as JSON

    def test_overlong_line_dropped_then_recovers(self) -> None:
        lb = LineBuffer(max_line_bytes=16)
        out = lb.feed(b"x" * 100 + b'\n{"ok":1}\n')
        self.assertEqual(out, ['{"ok":1}'])
        self.assertEqual(lb.overlong_dropped, 1)

    def test_invalid_utf8_does_not_raise(self) -> None:
        lb = LineBuffer()
        out = lb.feed(b'\xff\xfe{"a":1}\n')
        self.assertEqual(len(out), 1)


class ParseLineTests(unittest.TestCase):
    def test_valid(self) -> None:
        r = parse_line(json.dumps(ev("attempt_start", mode="challenge")))
        self.assertTrue(r.ok)
        self.assertEqual(r.event["mode"], "challenge")

    def test_malformed_json(self) -> None:
        for bad in ('{"event": "decision"', "not json", "{'event': 'decision'}", ""):
            r = parse_line(bad)
            self.assertFalse(r.ok, bad)
            self.assertTrue(r.error)

    def test_not_an_object(self) -> None:
        self.assertFalse(parse_line("[1,2,3]").ok)
        self.assertFalse(parse_line('"decision"').ok)
        self.assertFalse(parse_line("42").ok)

    def test_missing_or_non_string_event(self) -> None:
        self.assertFalse(parse_line('{"decision":"ACCEPT"}').ok)
        self.assertFalse(parse_line('{"event": 5}').ok)

    def test_unknown_event(self) -> None:
        r = parse_line('{"event":"self_destruct"}')
        self.assertFalse(r.ok)
        self.assertIn("unknown event", r.error)

    def test_deeply_nested_does_not_raise(self) -> None:
        parse_line("[" * 100000)  # RecursionError must be handled


class StateMachineTests(unittest.TestCase):
    def test_idle_start(self) -> None:
        s = idle_state()
        self.assertEqual(s.kind, "idle")
        self.assertEqual(s.body_rgb, COL_IDLE)

    def test_attempt_start_is_checking(self) -> None:
        s = reduce(idle_state(), ev("attempt_start"), 1.0)
        self.assertEqual((s.kind, s.body_rgb, text(s)), ("checking", COL_CHECKING, "Checking..."))

    def test_final_accept(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="ACCEPT", final=True), 1.0)
        self.assertEqual((s.kind, s.body_rgb, text(s)), ("accept", COL_ACCEPT, "ACCESS GRANTED"))

    def test_final_deny_and_challenge2_unavailable(self) -> None:
        for d in ("DENY", "CHALLENGE2_UNAVAILABLE"):
            s = reduce(idle_state(), ev("decision", decision=d, final=True), 1.0)
            self.assertEqual((s.kind, s.body_rgb, text(s)), ("deny", COL_DENY, "DENIED"), d)

    def test_non_final_accept_or_deny_ignored(self) -> None:
        base = reduce(idle_state(), ev("attempt_start"), 0.0)
        for d in ("ACCEPT", "DENY"):
            self.assertEqual(reduce(base, ev("decision", decision=d, final=False), 1.0), base)

    def test_retry_then_reverts_to_checking(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="RETRY", final=False), 10.0)
        self.assertEqual((s.kind, s.body_rgb, text(s)), ("retry", COL_RETRY, "TRY AGAIN"))
        self.assertEqual(tick(s, 10.0 + RETRY_DISPLAY_S - 0.1), s)
        back = tick(s, 10.0 + RETRY_DISPLAY_S)
        self.assertEqual(back.kind, "checking")

    def test_tick_leaves_final_states_alone(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="ACCEPT", final=True), 0.0)
        self.assertIs(tick(s, 9999.0), s)

    def test_challenge_required_is_orange_before_prompt(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="CHALLENGE1_REQUIRED", final=False), 1.0)
        self.assertEqual((s.kind, s.body_rgb), ("challenge", COL_CHALLENGE))

    def test_two_step_prompt_highlights_current_step(self) -> None:
        seq = ["LOOK_LEFT", "LOOK_RIGHT"]
        s0 = reduce(idle_state(), ev("challenge_prompt", step=0, steps=2, direction="LOOK_LEFT", sequence=seq), 1.0)
        self.assertEqual(s0.kind, "challenge")
        self.assertEqual(text(s0), "Look LEFT, / then RIGHT")
        cur0 = [seg.text for ln in s0.lines for seg in ln if seg.style == "current"]
        self.assertEqual(cur0, ["LEFT,"])
        s1 = reduce(s0, ev("challenge_prompt", step=1, steps=2, direction="LOOK_RIGHT", sequence=seq), 2.0)
        cur1 = [seg.text for ln in s1.lines for seg in ln if seg.style == "current"]
        self.assertEqual(cur1, ["RIGHT"])
        dim1 = [seg.text for ln in s1.lines for seg in ln if seg.text.startswith("LEFT")]
        self.assertEqual([seg.style for ln in s1.lines for seg in ln if seg.text.startswith("LEFT")], ["dim"])
        self.assertTrue(dim1)

    def test_one_step_prompt(self) -> None:
        s = reduce(idle_state(), ev("challenge_prompt", step=0, steps=1, direction="LOOK_RIGHT", sequence=["LOOK_RIGHT"]), 1.0)
        self.assertEqual(text(s), "Look RIGHT")

    def test_prompt_without_sequence_uses_direction(self) -> None:
        s = reduce(idle_state(), ev("challenge_prompt", step=0, steps=1, direction="LOOK_LEFT"), 1.0)
        self.assertEqual(text(s), "Look LEFT")

    def test_prompt_with_garbage_fields_does_not_raise(self) -> None:
        s = reduce(idle_state(), {"event": "challenge_prompt", "step": "x", "sequence": 5}, 1.0)
        self.assertEqual(s.kind, "challenge")
        s = reduce(idle_state(), {"event": "challenge_prompt", "step": 99, "sequence": ["LOOK_LEFT"]}, 1.0)
        self.assertEqual(text(s), "Look LEFT")

    def test_challenge_result_pass_returns_to_checking_fail_keeps(self) -> None:
        ch = reduce(idle_state(), ev("challenge_prompt", step=1, steps=2, direction="LOOK_RIGHT", sequence=["LOOK_LEFT", "LOOK_RIGHT"]), 1.0)
        self.assertEqual(reduce(ch, ev("challenge_result", passed=True), 2.0).kind, "checking")
        self.assertIs(reduce(ch, ev("challenge_result", passed=False), 2.0), ch)

    def test_final_state_persists_until_next_attempt_start(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="ACCEPT", final=True), 1.0)
        s = reduce(s, ev("attempt_end", final_decision="ACCEPT"), 2.0)
        self.assertEqual(s.kind, "accept")
        s = tick(s, 500.0)
        self.assertEqual(s.kind, "accept")
        s = reduce(s, ev("attempt_start"), 501.0)
        self.assertEqual(s.kind, "checking")

    def test_incomplete_attempt_returns_to_idle(self) -> None:
        busy = reduce(idle_state(), ev("attempt_start"), 1.0)
        self.assertEqual(reduce(busy, ev("decision", decision="INCOMPLETE", final=True), 2.0).kind, "idle")
        self.assertEqual(reduce(busy, ev("attempt_end", final_decision="INCOMPLETE"), 2.0).kind, "idle")

    def test_unknown_decision_value_ignored(self) -> None:
        s = reduce(idle_state(), ev("decision", decision="BANANA", final=True), 1.0)
        self.assertEqual(s.kind, "idle")

    def test_full_scenario_challenge_accept(self) -> None:
        seq = ["LOOK_RIGHT", "LOOK_LEFT"]
        kinds = []
        s = idle_state()
        for t, e in enumerate(
            [
                ev("attempt_start"),
                ev("decision", decision="CHALLENGE1_REQUIRED", final=False),
                ev("challenge_prompt", step=0, steps=2, direction=seq[0], sequence=seq),
                ev("challenge_prompt", step=1, steps=2, direction=seq[1], sequence=seq),
                ev("challenge_result", passed=True),
                ev("decision", decision="ACCEPT", final=True),
                ev("attempt_end", final_decision="ACCEPT"),
            ]
        ):
            s = reduce(s, e, float(t))
            kinds.append(s.kind)
        self.assertEqual(kinds, ["checking", "challenge", "challenge", "challenge", "checking", "accept", "accept"])


class EnrollEventTests(unittest.TestCase):
    def test_enroll_flow_success(self) -> None:
        s = reduce(idle_state(), ev("enroll_start", identity="user_1"), 1.0)
        self.assertEqual(s.kind, "enrolling")
        self.assertEqual(text(s), "ENROLLING")
        s = reduce(s, ev("enroll_progress", count=7, target=15), 2.0)
        self.assertEqual(text(s), "ENROLLING 7/15")
        s = reduce(s, ev("enroll_end", ok=True), 3.0)
        self.assertEqual(s.kind, "enrolled")
        self.assertEqual(text(s), "ENROLLED")
        s = reduce(s, ev("attempt_start"), 4.0)
        self.assertEqual(s.kind, "checking")

    def test_enroll_flow_failure(self) -> None:
        s = reduce(idle_state(), ev("enroll_start"), 0.0)
        s = reduce(s, ev("enroll_end", ok=False, reason="timeout"), 1.0)
        self.assertEqual(s.kind, "enroll_retry")
        self.assertEqual(text(s), "TRY AGAIN")
        s = reduce(s, ev("attempt_start"), 2.0)
        self.assertEqual(s.kind, "checking")

    def test_enroll_events_parse(self) -> None:
        for name in ("enroll_start", "enroll_progress", "enroll_end"):
            r = parse_line(json.dumps({"event": name, "count": 1, "target": 15}))
            self.assertTrue(r.ok, name)


class RealSenderCompatibilityTests(unittest.TestCase):
    """Events produced by the real liveness sender parse and drive the machine."""

    def test_real_encode_event_roundtrip(self) -> None:
        from webots_decision_sender import EVENTS, encode_event

        lb = LineBuffer()
        for i, name in enumerate(EVENTS):
            raw = encode_event(i + 1, name, {"attempt_id": "x", "decision": "ACCEPT", "final": True})
            (line,) = lb.feed(raw)
            r = parse_line(line)
            self.assertTrue(r.ok, name)
            self.assertEqual(r.event["event"], name)
        raw = encode_event(9, "decision", {"attempt_id": "x", "decision": "ACCEPT", "final": True})
        (line,) = lb.feed(raw)
        self.assertEqual(reduce(idle_state(), parse_line(line).event, 0.0).kind, "accept")


if __name__ == "__main__":
    unittest.main()
