"""Webots decision sender (fake socket) and attempt telemetry glue tests."""

from __future__ import annotations

import csv
import json
import tempfile
import threading
import time
import unittest
from enum import Enum
from types import SimpleNamespace

from attempt_logger import COLUMNS, AttemptLogger
from attempt_telemetry import AttemptTelemetry
from webots_decision_sender import (
    EVENT_ATTEMPT_START,
    EVENT_DECISION,
    WebotsDecisionSender,
    encode_event,
)


class FakeSock:
    def __init__(self, fail_send: bool = False) -> None:
        self.chunks: list[bytes] = []
        self.closed = False
        self.fail_send = fail_send
        self.timeout = None

    def settimeout(self, t) -> None:
        self.timeout = t

    def sendall(self, data: bytes) -> None:
        if self.fail_send:
            raise BrokenPipeError("peer gone")
        self.chunks.append(data)

    def close(self) -> None:
        self.closed = True

    def lines(self) -> list[dict]:
        raw = b"".join(self.chunks).decode("utf-8")
        return [json.loads(x) for x in raw.splitlines() if x]


class Factory:
    def __init__(self, socks=None, refuse: bool = False, delay: float = 0.0) -> None:
        self.socks = list(socks or [])
        self.refuse = refuse
        self.delay = delay
        self.calls: list[tuple[str, int, float]] = []
        self.made: list[FakeSock] = []

    def __call__(self, host, port, timeout):
        self.calls.append((host, port, timeout))
        if self.delay:
            time.sleep(self.delay)
        if self.refuse:
            raise ConnectionRefusedError("no webots")
        s = self.socks.pop(0) if self.socks else FakeSock()
        self.made.append(s)
        return s


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class SenderTests(unittest.TestCase):
    def test_default_off_is_noop(self) -> None:
        s = WebotsDecisionSender()
        self.assertFalse(s.enabled)
        self.assertFalse(s.emit(EVENT_ATTEMPT_START, attempt_id="a"))
        self.assertTrue(s.flush(0.1))
        self.assertFalse(s.connected)
        s.close()

    def test_sends_json_lines_with_sequence(self) -> None:
        f = Factory()
        s = WebotsDecisionSender("127.0.0.1", 5020, socket_factory=f)
        s.emit(EVENT_ATTEMPT_START, attempt_id="a1", mode="challenge")
        s.emit(EVENT_DECISION, attempt_id="a1", decision="ACCEPT", final=True)
        self.assertTrue(s.flush(2.0))
        self.assertTrue(s.connected)
        self.assertEqual(f.calls[0][:2], ("127.0.0.1", 5020))
        msgs = f.made[0].lines()
        self.assertEqual([m["event"] for m in msgs], ["attempt_start", "decision"])
        self.assertEqual([m["seq"] for m in msgs], [1, 2])
        self.assertEqual(msgs[0]["v"], 1)
        self.assertEqual(msgs[1]["decision"], "ACCEPT")
        self.assertIn("ts", msgs[0])
        s.close()
        self.assertTrue(f.made[0].closed)

    def test_connection_refused_never_raises_or_blocks(self) -> None:
        f = Factory(refuse=True)
        s = WebotsDecisionSender("127.0.0.1", 5020, socket_factory=f)
        t0 = time.perf_counter()
        for i in range(10):
            s.emit(EVENT_DECISION, decision="DENY", n=i)
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertTrue(s.flush(2.0))
        self.assertFalse(s.connected)
        self.assertEqual(s.sent, 0)
        self.assertEqual(s.dropped, 10)
        s.close()

    def test_reconnect_is_rate_limited(self) -> None:
        clock = Clock()
        f = Factory(refuse=True)
        s = WebotsDecisionSender(
            "h", 1, socket_factory=f, clock=clock, reconnect_interval_s=2.0
        )
        for _ in range(5):
            s.emit(EVENT_DECISION)
        s.flush(2.0)
        self.assertEqual(len(f.calls), 1)  # one try, then back-off
        clock.t += 2.5
        f.refuse = False
        s.emit(EVENT_DECISION, decision="ACCEPT")
        s.flush(2.0)
        self.assertEqual(len(f.calls), 2)
        self.assertTrue(s.connected)
        self.assertEqual(s.sent, 1)
        s.close()

    def test_send_failure_drops_event_and_reconnects_later(self) -> None:
        clock = Clock()
        f = Factory(socks=[FakeSock(fail_send=True), FakeSock()])
        s = WebotsDecisionSender(
            "h", 1, socket_factory=f, clock=clock, reconnect_interval_s=2.0
        )
        s.emit(EVENT_DECISION, decision="DENY")
        s.flush(2.0)
        self.assertFalse(s.connected)
        self.assertTrue(f.made[0].closed)
        self.assertEqual(s.dropped, 1)
        clock.t += 3.0
        s.emit(EVENT_DECISION, decision="ACCEPT")
        s.flush(2.0)
        self.assertTrue(s.connected)
        self.assertEqual([m["decision"] for m in f.made[1].lines()], ["ACCEPT"])
        s.close()

    def test_slow_connect_does_not_block_emit_and_full_queue_drops(self) -> None:
        gate = threading.Event()

        def slow_factory(host, port, timeout):
            gate.wait(2.0)
            raise ConnectionRefusedError

        s = WebotsDecisionSender(
            "h", 1, socket_factory=slow_factory, queue_size=4
        )
        t0 = time.perf_counter()
        results = [s.emit(EVENT_DECISION, n=i) for i in range(50)]
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertIn(False, results)  # overflow dropped, not blocked
        self.assertGreater(s.dropped, 0)
        gate.set()
        s.close(flush_timeout_s=1.0)

    def test_unserializable_field_and_emit_after_close(self) -> None:
        f = Factory()
        s = WebotsDecisionSender("h", 1, socket_factory=f)
        self.assertTrue(s.emit(EVENT_DECISION, weird=object()))
        s.flush(2.0)
        self.assertEqual(len(f.made[0].lines()), 1)
        s.close()
        self.assertFalse(s.emit(EVENT_DECISION))

    def test_encode_event_is_single_line(self) -> None:
        b = encode_event(7, "decision", {"reason": "a\nb"})
        self.assertEqual(b.count(b"\n"), 1)
        self.assertTrue(b.endswith(b"\n"))


class _D(Enum):
    ACCEPT = "ACCEPT"
    DENY = "DENY"
    RETRY = "RETRY"
    CHALLENGE1_REQUIRED = "CHALLENGE1_REQUIRED"
    LOOK_LEFT = "LOOK_LEFT"
    LOOK_RIGHT = "LOOK_RIGHT"
    MATCH = "MATCH"


class FakeSender:
    connected = True

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, event, **fields):
        self.events.append((event, fields))
        return True


def _route(decision, reason="r", pad="REAL", ident="MATCH"):
    return SimpleNamespace(
        decision=decision, reason=reason, pad_state=pad, identity_state=ident
    )


def _attempt(**kw):
    base = dict(
        attempt_id="att-1",
        last_decision=_D.ACCEPT,
        last_reason="post_c1_pad_real_and_match",
        pad_state="REAL",
        pad_median=0.97,
        identity=SimpleNamespace(
            state=_D.MATCH, best_identity="Seif", decision_distance=3.1
        ),
    )
    base.update(kw)
    return SimpleNamespace(**base)


class TelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.logger = AttemptLogger(self._td.name)
        self.sender = FakeSender()
        self.clock = Clock()
        self.tele = AttemptTelemetry(
            mode="challenge",
            c1_steps=2,
            label="REAL",
            sender=self.sender,
            logger=self.logger,
            clock=self.clock,
        )

    def _rows(self) -> list[dict]:
        out = []
        for p in sorted(self.logger.log_dir.glob("attempts_*.csv")):
            with p.open(newline="", encoding="utf-8") as f:
                out.extend(csv.DictReader(f))
        return out

    def test_full_challenge_accept_path(self) -> None:
        a = _attempt()
        self.tele.start(a)
        self.tele.on_route(a, _route(_D.RETRY, "pad_invalid_retry"))
        self.tele.on_route(a, _route(_D.CHALLENGE1_REQUIRED, "joint_uncertain"))
        seq = (_D.LOOK_LEFT, _D.LOOK_RIGHT)
        self.tele.on_challenge_prompt(a, 0, 2, _D.LOOK_LEFT, seq)
        self.tele.on_challenge_prompt(a, 1, 2, _D.LOOK_RIGHT, seq)
        self.tele.on_challenge_result(a, passed=True, fail_reason="NONE", sequence=seq)
        self.clock.t += 12.34
        self.tele.on_route(a, _route(_D.ACCEPT, "post_c1_pad_real_and_match"))
        names = [e for e, _ in self.sender.events]
        self.assertEqual(
            names,
            [
                "attempt_start", "decision", "decision", "challenge_prompt",
                "challenge_prompt", "challenge_result", "decision", "attempt_end",
            ],
        )
        prompts = [f for e, f in self.sender.events if e == "challenge_prompt"]
        self.assertEqual(
            [(p["step"], p["steps"], p["direction"]) for p in prompts],
            [(0, 2, "LOOK_LEFT"), (1, 2, "LOOK_RIGHT")],
        )
        final = [f for e, f in self.sender.events if e == "decision"][-1]
        self.assertTrue(final["final"])
        self.assertEqual(final["decision"], "ACCEPT")
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(tuple(r.keys()), COLUMNS)
        self.assertEqual(r["final_decision"], "ACCEPT")
        self.assertEqual(r["windows"], "3")
        self.assertEqual(r["retries"], "1")
        self.assertEqual(r["c1_sequence"], "LOOK_LEFT>LOOK_RIGHT")
        self.assertEqual(r["c1_result"], "PASS")
        self.assertEqual(r["duration_s"], "12.34")
        self.assertEqual(r["scenario_label"], "REAL")
        self.assertEqual(r["webots_connected"], "True")
        self.assertEqual(r["matched_id"], "Seif")
        self.assertEqual(r["mode"], "challenge")
        self.assertEqual(r["c1_steps"], "2")

    def test_finish_is_idempotent(self) -> None:
        a = _attempt()
        self.tele.start(a)
        self.tele.on_route(a, _route(_D.ACCEPT))
        self.tele.ensure_finished(a)
        self.tele.abandon(a)
        self.assertEqual(len(self._rows()), 1)

    def test_ensure_finished_covers_non_route_denies(self) -> None:
        a = _attempt(last_decision=_D.DENY, last_reason="pose_recenter_timeout")
        self.tele.start(a)
        self.tele.ensure_finished(a)
        rows = self._rows()
        self.assertEqual(rows[0]["final_decision"], "DENY")
        self.assertEqual(rows[0]["deny_kind"], "other")

    def test_deny_kinds_spoof_and_no_face_logged_separately(self) -> None:
        for reason in ("pad_spoof", "pad_invalid_retries_exhausted"):
            a = _attempt(last_decision=_D.DENY, last_reason=reason)
            self.tele.start(a)
            self.tele.on_route(a, _route(_D.DENY, reason))
        kinds = [r["deny_kind"] for r in self._rows()]
        self.assertEqual(kinds, ["spoof", "no_face"])

    def test_abandon_writes_incomplete_and_counters_reset_per_attempt(self) -> None:
        a = _attempt(last_decision=_D.RETRY)
        self.tele.start(a)
        self.tele.on_route(a, _route(_D.RETRY))
        self.tele.abandon(a, "reset")
        b = _attempt(attempt_id="att-2")
        self.tele.start(b)
        self.tele.on_route(b, _route(_D.ACCEPT))
        rows = self._rows()
        self.assertEqual(rows[0]["final_decision"], "INCOMPLETE")
        self.assertEqual(rows[0]["deny_kind"], "")
        self.assertEqual(rows[0]["retries"], "1")
        self.assertEqual(rows[1]["windows"], "1")
        self.assertEqual(rows[1]["retries"], "0")
        self.assertEqual(rows[1]["c1_sequence"], "")

    def test_failed_challenge_result_recorded(self) -> None:
        a = _attempt(last_decision=_D.DENY, last_reason="challenge1_failed:TIMEOUT")
        self.tele.start(a)
        self.tele.on_challenge_result(
            a, passed=False, fail_reason="TIMEOUT", sequence=(_D.LOOK_LEFT,)
        )
        self.tele.ensure_finished(a)
        r = self._rows()[0]
        self.assertEqual(r["c1_result"], "FAIL:TIMEOUT")
        self.assertEqual(r["deny_kind"], "challenge_fail")

    def test_telemetry_never_raises(self) -> None:
        class Boom:
            connected = False

            def emit(self, *a, **k):
                raise RuntimeError("sender exploded")

        class BoomLogger:
            def write(self, rec):
                raise OSError("disk full")

        t = AttemptTelemetry(sender=Boom(), logger=BoomLogger())
        a = _attempt()
        t.start(a)
        t.on_route(a, _route(_D.RETRY))
        t.on_challenge_prompt(a, 0, 1, _D.LOOK_LEFT, (_D.LOOK_LEFT,))
        t.on_route(a, _route(_D.ACCEPT))
        t.ensure_finished(a)
        t.abandon(a)

    def test_disabled_sender_and_no_logger_ok(self) -> None:
        t = AttemptTelemetry(sender=WebotsDecisionSender(), logger=None)
        a = _attempt()
        t.start(a)
        t.on_route(a, _route(_D.ACCEPT))
        self.assertFalse(t.webots_connected)


if __name__ == "__main__":
    unittest.main()
