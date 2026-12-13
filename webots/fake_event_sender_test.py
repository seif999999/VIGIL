"""Scripted scenarios must parse and drive the robot state machine as intended."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "controllers" / "vigil_robot_listener"))

from event_parser import LineBuffer, idle_state, parse_line, reduce  # noqa: E402
from fake_event_sender import SCENARIOS, main, run  # noqa: E402


def replay(name: str):
    sent: list[bytes] = []
    run("h", 0, [name], 1.0, send=sent.append, sleep=lambda s: None)
    lb, state, kinds, events = LineBuffer(), idle_state(), [], []
    for i, chunk in enumerate(sent):
        for line in lb.feed(chunk):
            r = parse_line(line)
            assert r.ok, (name, r.error)
            events.append(r.event)
            state = reduce(state, r.event, float(i))
            kinds.append(state.kind)
    return events, kinds


class ScenarioTests(unittest.TestCase):
    def test_genuine_accept(self) -> None:
        _, kinds = replay("genuine_accept")
        self.assertEqual(kinds[-1], "accept")

    def test_spoof_deny(self) -> None:
        events, kinds = replay("spoof_deny")
        self.assertEqual(kinds[-1], "deny")
        self.assertEqual([e for e in events if e["event"] == "decision"][-1]["deny_kind"], "spoof")

    def test_uncertain_challenge_two_prompts_then_accept(self) -> None:
        events, kinds = replay("uncertain_challenge_accept")
        prompts = [e for e in events if e["event"] == "challenge_prompt"]
        self.assertEqual([(p["step"], p["direction"]) for p in prompts],
                         [(0, "LOOK_LEFT"), (1, "LOOK_RIGHT")])
        self.assertIn("challenge", kinds)
        self.assertEqual(kinds[-1], "accept")

    def test_retry_then_deny(self) -> None:
        events, kinds = replay("retry_deny")
        self.assertEqual(kinds.count("retry"), 2)
        self.assertEqual(kinds[-1], "deny")

    def test_all_scenarios_registered_and_sequence_numbers_increase(self) -> None:
        self.assertEqual(set(SCENARIOS), {"genuine_accept", "spoof_deny",
                                          "uncertain_challenge_accept", "retry_deny"})
        events, _ = replay("uncertain_challenge_accept")
        seqs = [e["seq"] for e in events]
        self.assertEqual(seqs, sorted(seqs))

    def test_connection_failure_returns_2_without_raising(self) -> None:
        self.assertEqual(run("127.0.0.1", 1, ["genuine_accept"], 0.0), 2)

    def test_unknown_scenario_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            main(["--scenario", "nope"])


if __name__ == "__main__":
    unittest.main()
