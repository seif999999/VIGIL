"""Neck probe sequence, PAD exclusion, and replay drop. No network."""

from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from live_research_e2e_auth import AttemptState, _init_attempt_session, build_arg_parser
from neck_probe import (
    NECK_PROBE_PHASE,
    NeckProbeController,
    attach_neck_probe_meta,
    neck_probe_blocks_auth,
    phase_label_for_recording,
    plan_neck_probe,
)
from replay_rule_sets import dedup_frames
from research_e2e_decision import E2EPhase
from research_e2e_pad import FrozenPadWindowBuffer
from research_recording import AttemptRecorder
from session_research_log import SessionResearchLabels


class ManualClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt

    def sleep(self, dt: float) -> None:
        self.t += dt


class FixedRng:
    def __init__(self, delay: float = 0.35, amplitude: int = 13, sign_bit: int = 1) -> None:
        self.delay = delay
        self.amplitude = amplitude
        self.sign_bit = sign_bit

    def uniform(self, _a: float, _b: float) -> float:
        return self.delay

    def randint(self, _a: int, _b: int) -> int:
        return self.amplitude

    def randrange(self, _n: int) -> int:
        return self.sign_bit


class _Resp:
    def __init__(self, content: bytes, ok: bool = True, status_code: int = 200) -> None:
        self.content = content
        self.ok = ok
        self.status_code = status_code


class FakeYansheeHttpClient:
    """Stands in for YansheeHttpClient.request_ex. No sockets."""

    def __init__(self, *, clock: ManualClock | None = None, fail_puts=(), fail_reads: bool = False) -> None:
        self.clock = clock
        self.fail_puts = set(fail_puts)
        self.fail_reads = fail_reads
        self.puts: list[dict] = []
        self.angle = 90
        self.put_count = 0

    def url_for(self, path: str) -> str:
        return f"http://fake/{path}"

    def request_ex(self, method, path, **kwargs):
        if method == "GET":
            if self.fail_reads:
                return None, "read failed"
            body = json.dumps({"code": 0, "data": {"NeckLR": self.angle}}).encode()
            return _Resp(body), None
        if method == "PUT":
            self.put_count += 1
            payload = dict(kwargs.get("json") or {})
            self.puts.append(payload)
            if self.clock is not None:
                self.clock.advance(0.01)
            if self.put_count in self.fail_puts:
                return None, "put failed"
            angles = payload.get("angles") or {}
            if "NeckLR" in angles:
                self.angle = angles["NeckLR"]
            body = json.dumps(
                {"code": 0, "data": {"NeckLR": True}, "msg": "success"}
            ).encode()
            return _Resp(body), None
        return None, f"unexpected {method} {path}"


class FakeRecorder:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.state = {"labels": {"condition": "room"}, "finished": False}

    def event(self, name, **values):
        row = {"event": name}
        row.update(values)
        self.events.append(row)

    def _state(self):
        return self.state


def _controller(client, clock, rng=None) -> NeckProbeController:
    return NeckProbeController(
        center=90,
        client=client,
        rng=rng if rng is not None else FixedRng(),
        clock=clock,
        sleep=clock.sleep,
    )


def _attempt(rec=None) -> AttemptState:
    attempt = AttemptState()
    attempt.attempt_id = "attempt-1"
    attempt.recorder = rec
    return attempt


class NeckProbeSequenceTests(unittest.TestCase):
    def test_default_off_and_robot_only(self) -> None:
        off = build_arg_parser().parse_args([])
        self.assertFalse(off.neck_probe)
        self.assertIsNone(NeckProbeController.maybe_create(off))
        webcam = build_arg_parser().parse_args(["--neck-probe", "--camera", "0"])
        self.assertIsNone(NeckProbeController.maybe_create(webcam))
        robot = build_arg_parser().parse_args(
            ["--neck-probe", "--camera", "robot", "--robot-ip", "127.0.0.1", "--robot-neck-center", "90"]
        )
        probe = NeckProbeController.maybe_create(robot)
        self.assertIsNotNone(probe)
        assert probe is not None
        self.assertEqual(probe.center, 90)
        self.assertIsInstance(probe._rng(), random.SystemRandom)

    def test_systemrandom_amplitude_and_sign(self) -> None:
        rng = random.SystemRandom()
        signs = set()
        for _ in range(80):
            plan = plan_neck_probe(90, rng)
            self.assertGreaterEqual(plan.amplitude, 10)
            self.assertLessEqual(plan.amplitude, 15)
            self.assertGreaterEqual(plan.delay_s, 0.3)
            self.assertLessEqual(plan.delay_s, 1.0)
            self.assertIn(plan.sign, ("+", "-"))
            delta = plan.amplitude if plan.sign == "+" else -plan.amplitude
            self.assertEqual(plan.target_angle, 90 + delta)
            signs.add(plan.sign)
        self.assertEqual(signs, {"+", "-"})

    def test_sequence_logs_puts_and_readbacks(self) -> None:
        clock = ManualClock()
        client = FakeYansheeHttpClient(clock=clock)
        rec = FakeRecorder()
        attempt = _attempt(rec)
        ok = _controller(client, clock, FixedRng(delay=0.35, amplitude=13, sign_bit=1)).run_sequence(attempt)
        self.assertTrue(ok)
        self.assertEqual(len(client.puts), 2)
        self.assertEqual(client.puts[0]["angles"]["NeckLR"], 77)
        self.assertEqual(client.puts[0]["runtime"], 1200)
        self.assertEqual(client.puts[1]["angles"]["NeckLR"], 90)
        self.assertEqual(client.puts[1]["runtime"], 1200)
        start = [e for e in rec.events if e["event"] == "neck_probe_start"]
        self.assertEqual(len(start), 1)
        self.assertEqual(start[0]["center"], 90)
        self.assertEqual(start[0]["target_angle"], 77)
        self.assertEqual(start[0]["amplitude"], 13)
        self.assertEqual(start[0]["sign"], "-")
        self.assertAlmostEqual(start[0]["delay_s"], 0.35)
        self.assertIsInstance(start[0]["perf_t"], float)
        puts = [e for e in rec.events if e["event"] == "neck_probe_put"]
        self.assertEqual(len(puts), 2)
        self.assertEqual([p["target_angle"] for p in puts], [77, 90])
        for put in puts:
            self.assertEqual(put["runtime_ms"], 1200)
            self.assertTrue(put["ok"])
            self.assertIsNone(put["error"])
            self.assertLessEqual(put["perf_t_before"], put["perf_t_after"])
            self.assertEqual(put["perf_t"], put["perf_t_before"])
        reads = [e for e in rec.events if e["event"] == "neck_probe_readback"]
        self.assertGreaterEqual(len(reads), 10)
        gaps = [b["perf_t"] - a["perf_t"] for a, b in zip(reads, reads[1:])]
        self.assertTrue(gaps)
        self.assertTrue(all(0 < gap <= 0.1 + 1e-9 for gap in gaps))
        self.assertTrue(any(abs(gap - 0.1) < 1e-9 for gap in gaps))
        for read in reads:
            self.assertIsInstance(read["perf_t"], float)
            self.assertIsInstance(read["angle"], int)
        end = [e for e in rec.events if e["event"] == "neck_probe_end"]
        self.assertEqual(len(end), 1)
        self.assertTrue(end[0]["ok"])
        self.assertIsInstance(end[0]["perf_t"], float)
        self.assertEqual(
            rec.state["labels"]["neck_probe"],
            {"enabled": True, "amplitude": 13, "sign": "-"},
        )
        self.assertEqual(rec.state["neck_probe"]["amplitude"], 13)
        self.assertLess(clock.t, 1000 + 0.35 + 1.7 + 1.2 + 0.2)

    def test_put_failure_returns_to_center_and_does_not_raise(self) -> None:
        clock = ManualClock()
        client = FakeYansheeHttpClient(clock=clock, fail_puts={1})
        rec = FakeRecorder()
        attempt = _attempt(rec)
        ok = _controller(client, clock).run_sequence(attempt)
        self.assertFalse(ok)
        self.assertEqual(len(client.puts), 2)
        self.assertEqual(client.puts[1]["angles"]["NeckLR"], 90)
        puts = [e for e in rec.events if e["event"] == "neck_probe_put"]
        self.assertFalse(puts[0]["ok"])
        self.assertEqual(puts[0]["error"], "put failed")
        self.assertEqual(puts[1]["target_angle"], 90)
        end = [e for e in rec.events if e["event"] == "neck_probe_end"]
        self.assertEqual(end[0]["ok"], False)
        # Failed outbound command must not run the hold + return wait.
        self.assertLess(clock.t, 1000.0 + 1.0)

    def test_both_puts_fail_does_not_raise(self) -> None:
        clock = ManualClock()
        client = FakeYansheeHttpClient(clock=clock, fail_puts={1, 2})
        rec = FakeRecorder()
        ok = _controller(client, clock).run_sequence(_attempt(rec))
        self.assertFalse(ok)
        self.assertEqual([p["angles"]["NeckLR"] for p in client.puts], [77, 90])
        end = [e for e in rec.events if e["event"] == "neck_probe_end"]
        self.assertFalse(end[-1]["ok"])

    def test_read_failure_returns_to_center_and_does_not_raise(self) -> None:
        clock = ManualClock()
        client = FakeYansheeHttpClient(clock=clock, fail_reads=True)
        rec = FakeRecorder()
        ok = _controller(client, clock).run_sequence(_attempt(rec))
        self.assertFalse(ok)
        self.assertEqual(len(client.puts), 1)
        self.assertEqual(client.puts[0]["angles"]["NeckLR"], 90)
        reads = [e for e in rec.events if e["event"] == "neck_probe_readback"]
        self.assertTrue(reads)
        self.assertIsNone(reads[0]["angle"])
        self.assertFalse(reads[0]["ok"])
        self.assertIn("read failed", reads[0]["error"])
        end = [e for e in rec.events if e["event"] == "neck_probe_end"]
        self.assertFalse(end[0]["ok"])

    def test_probe_frames_excluded_from_pad_until_reset(self) -> None:
        clock = ManualClock()
        client = FakeYansheeHttpClient(clock=clock)
        rec = FakeRecorder()
        attempt = _attempt(rec)
        ctl = _controller(client, clock, FixedRng(delay=0.3, amplitude=10, sign_bit=0))
        attempt.neck_probe = ctl
        buf = FrozenPadWindowBuffer()
        self.assertFalse(neck_probe_blocks_auth(AttemptState()))
        ctl.start(attempt)
        self.assertTrue(neck_probe_blocks_auth(attempt))
        self.assertEqual(attempt.recording_phase_override, NECK_PROBE_PHASE)
        self.assertEqual(phase_label_for_recording(attempt), "NECK_PROBE")
        if not neck_probe_blocks_auth(attempt):
            buf.add(perf_t=clock(), eval_row={"face_decision": "FACE_OK"})
        self.assertEqual(buf.n_frames(), 0)
        thread = ctl._thread
        assert thread is not None
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        # A frame that slipped in before the sweep finished is wiped.
        buf.add(perf_t=1.0, eval_row={"face_decision": "FACE_OK"})
        self.assertEqual(buf.n_frames(), 1)
        ctl.acknowledge(attempt, buf)
        self.assertFalse(neck_probe_blocks_auth(attempt))
        self.assertIsNone(attempt.recording_phase_override)
        self.assertEqual(phase_label_for_recording(attempt), E2EPhase.COLLECTING_PAD.value)
        self.assertEqual(buf.n_frames(), 0)
        if not neck_probe_blocks_auth(attempt):
            buf.add(perf_t=5.0, eval_row={"face_decision": "FACE_OK"})
        self.assertEqual(buf.n_frames(), 1)
        self.assertEqual(buf.window_t0_perf, 5.0)
        puts = [e for e in rec.events if e["event"] == "neck_probe_put"]
        self.assertEqual(puts[0]["target_angle"], 100)
        start = [e for e in rec.events if e["event"] == "neck_probe_start"][0]
        self.assertEqual(start["sign"], "+")
        self.assertEqual(start["amplitude"], 10)


class RecordingAndReplayTests(unittest.TestCase):
    def test_frames_csv_phase_and_meta_labels(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        attempt = AttemptState(auth_mode="passive")
        _init_attempt_session(attempt)
        rec = AttemptRecorder(
            root / "records",
            attempt,
            labels=SessionResearchLabels(condition="room"),
            thresholds={},
            camera_source="robot",
        )
        attempt.recorder = rec
        self.addCleanup(rec.close)
        attach_neck_probe_meta(
            attempt, {"enabled": True, "amplitude": 12, "sign": "+"}
        )
        rec.update_labels(SessionResearchLabels(condition="room"))
        attempt.recording_phase_override = NECK_PROBE_PHASE
        rec.frame(np.zeros((8, 8, 3), dtype=np.uint8))
        attempt.recording_phase_override = None
        rec.frame(np.full((8, 8, 3), 9, dtype=np.uint8))
        rec.finish("INCOMPLETE", "reset")
        rec.close(timeout=10)
        record = Path(attempt.record_path)
        with (record / "frames.csv").open(encoding="utf-8", newline="") as fh:
            phases = [row["phase"] for row in csv.DictReader(fh)]
        self.assertEqual(phases, ["NECK_PROBE", "COLLECTING_PAD"])
        meta = json.loads((record / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["labels"]["condition"], "room")
        self.assertEqual(
            meta["labels"]["neck_probe"],
            {"enabled": True, "amplitude": 12, "sign": "+"},
        )
        self.assertEqual(meta["neck_probe"]["sign"], "+")

    def test_replay_dedup_drops_neck_probe_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / "rec"
            frames = record / "frames"
            frames.mkdir(parents=True)
            a = b"\xff\xd8\xff\xd9"
            b = b"\xff\xd8\xff\xd8"
            blobs = [a, a, a, b, b]
            phases = [
                "NECK_PROBE",
                "COLLECTING_PAD",
                "COLLECTING_PAD",
                "COLLECTING_PAD",
                "NECK_PROBE",
            ]
            times = ["0.2", "1.0", "1.1", "2.0", "2.4"]
            fields = [
                "frame_idx", "perf_t", "utc", "phase",
                "c1_instruction", "c1_step", "c2_sentence_id",
            ]
            with (record / "frames.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                for i, (blob, phase, perf_t) in enumerate(zip(blobs, phases, times)):
                    (frames / f"{i:06d}.jpg").write_bytes(blob)
                    writer.writerow(
                        {
                            "frame_idx": str(i),
                            "perf_t": perf_t,
                            "utc": "",
                            "phase": phase,
                            "c1_instruction": "",
                            "c1_step": "",
                            "c2_sentence_id": "",
                        }
                    )
            out, kept, total = dedup_frames(record, root / "out", "abc")
            # Three non-probe rows, then identical-byte dedup keeps two.
            self.assertEqual((kept, total), (2, 3))
            with (out / "frames.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["phase"] for r in rows], ["COLLECTING_PAD", "COLLECTING_PAD"])
            self.assertEqual([r["perf_t"] for r in rows], ["1.0", "2.0"])
            self.assertEqual((out / "000000.jpg").read_bytes(), a)
            self.assertEqual((out / "000001.jpg").read_bytes(), b)


if __name__ == "__main__":
    unittest.main()
