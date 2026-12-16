"""Data-only NeckLR sweep before the PAD window (--neck-probe, robot camera).

The sweep is observational. A failed servo call is logged, the neck is sent
back to center, and the attempt continues. It never changes a verdict.
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from session_camera import is_robot_camera
from yanshee_neck_center import clamp_neck, put_neck_lr, read_neck_lr

NECK_PROBE_PHASE = "NECK_PROBE"
NECK_PROBE_DELAY_MIN_S = 0.3
NECK_PROBE_DELAY_MAX_S = 1.0
NECK_PROBE_AMPLITUDE_MIN = 10
NECK_PROBE_AMPLITUDE_MAX = 15
NECK_PROBE_RUNTIME_MS = 1200
NECK_PROBE_HOLD_S = 0.5
NECK_PROBE_POLL_S = 0.1


class NeckProbeServoError(Exception):
    """A NeckLR read or write failed. The attempt itself must continue."""


@dataclass(frozen=True)
class NeckProbePlan:
    delay_s: float
    amplitude: int
    sign: str
    target_angle: int
    center: int


def plan_neck_probe(center: int, rng: random.SystemRandom | None = None) -> NeckProbePlan:
    """Random delay, amplitude 10..15 deg, and sign. ``rng`` defaults to SystemRandom."""
    src = rng if rng is not None else random.SystemRandom()
    delay_s = float(src.uniform(NECK_PROBE_DELAY_MIN_S, NECK_PROBE_DELAY_MAX_S))
    delay_s = min(NECK_PROBE_DELAY_MAX_S, max(NECK_PROBE_DELAY_MIN_S, delay_s))
    amplitude = int(src.randint(NECK_PROBE_AMPLITUDE_MIN, NECK_PROBE_AMPLITUDE_MAX))
    amplitude = min(NECK_PROBE_AMPLITUDE_MAX, max(NECK_PROBE_AMPLITUDE_MIN, amplitude))
    sign = "+" if int(src.randrange(2)) == 0 else "-"
    delta = amplitude if sign == "+" else -amplitude
    home = clamp_neck(center)
    return NeckProbePlan(
        delay_s=delay_s,
        amplitude=amplitude,
        sign=sign,
        target_angle=clamp_neck(home + delta),
        center=home,
    )


def phase_label_for_recording(attempt: Any) -> str:
    """Phase written to frames.csv. Override is set only while the probe runs."""
    override = getattr(attempt, "recording_phase_override", None)
    if override:
        return str(override)
    phase = getattr(attempt, "phase", "")
    return str(getattr(phase, "value", phase))


def neck_probe_blocks_auth(attempt: Any) -> bool:
    """True while probe frames must be recorded and kept out of PAD / identity."""
    probe = getattr(attempt, "neck_probe", None)
    if probe is None:
        return False
    blocks = getattr(probe, "blocks_pad", None)
    if not callable(blocks):
        return False
    return bool(blocks())


def attach_neck_probe_meta(attempt: Any, meta: dict[str, Any]) -> None:
    """Store probe fields on the attempt and in the open recording labels."""
    stored = {
        "enabled": bool(meta.get("enabled", True)),
        "amplitude": meta.get("amplitude"),
        "sign": meta.get("sign"),
    }
    attempt.neck_probe_meta = dict(stored)
    rec = getattr(attempt, "recorder", None)
    state_fn = getattr(rec, "_state", None)
    if not callable(state_fn):
        return
    try:
        state = state_fn()
    except Exception:
        return
    if not isinstance(state, dict):
        return
    state["neck_probe"] = dict(stored)
    labels = state.get("labels")
    if isinstance(labels, dict):
        labels["neck_probe"] = dict(stored)


def start_neck_probe_after_center(attempt: Any, *, telemetry_hold: bool = False) -> None:
    """Start the sweep once this attempt's neck centering has been issued."""
    probe = getattr(attempt, "neck_probe", None)
    if probe is None or telemetry_hold:
        return
    phase = getattr(getattr(attempt, "phase", None), "value", None)
    if phase == "CHALLENGE1_RUNNING":
        return
    nc = getattr(attempt, "neck_center", None)
    aid = str(getattr(attempt, "attempt_id", "") or "")
    if nc is not None:
        centered = getattr(nc, "_centered_attempts", ())
        if not aid or aid not in centered:
            return
    start = getattr(probe, "start", None)
    if callable(start):
        start(attempt)


def service_neck_probe(attempt: Any, pad_buf: Any) -> None:
    """Start the probe if centering finished, and reset PAD when the sweep ends."""
    start_neck_probe_after_center(attempt)
    probe = getattr(attempt, "neck_probe", None)
    ack = getattr(probe, "acknowledge", None)
    if callable(ack):
        ack(attempt, pad_buf)


class NeckProbeController:
    """Background NeckLR out-and-back. Frame loop keeps reading while this runs."""

    def __init__(
        self,
        *,
        center: int = 90,
        client: Any = None,
        rng: random.SystemRandom | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        self.center = clamp_neck(center)
        self.client = client
        self.rng = rng
        self.clock = clock
        self.sleep = sleep
        self._stop = stop
        self._abort = threading.Event()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._attempt: Any = None
        self._blocking = False
        self._started_attempts: set[str] = set()
        self._center_sent = False

    @classmethod
    def maybe_create(cls, args: argparse.Namespace) -> NeckProbeController | None:
        if not bool(getattr(args, "neck_probe", False)):
            return None
        if not is_robot_camera(getattr(args, "camera", 0)):
            return None
        center = int(getattr(args, "robot_neck_center", 90))
        return cls(center=center)

    def bind(self, client: Any, stop: threading.Event | None = None) -> None:
        self.client = client
        if stop is not None:
            self._stop = stop

    def blocks_pad(self) -> bool:
        return bool(self._blocking)

    def start(self, attempt: Any) -> None:
        """Begin one sweep for this attempt. No-op if it already started."""
        if self.client is None:
            return
        aid = str(getattr(attempt, "attempt_id", "") or "")
        with self._lock:
            if aid and aid in self._started_attempts:
                return
            thread = self._thread
        if thread is not None and thread.is_alive():
            self._abort.set()
            thread.join(timeout=3.0)
            if thread.is_alive():
                return
        with self._lock:
            if aid and aid in self._started_attempts:
                return
            if aid:
                self._started_attempts.add(aid)
            self._abort.clear()
            self._done.clear()
            self._blocking = True
            self._attempt = attempt
            attempt.recording_phase_override = NECK_PROBE_PHASE
            self._thread = threading.Thread(
                target=self._run_body, name="neck-probe", daemon=True
            )
            self._thread.start()

    def acknowledge(self, attempt: Any, pad_buf: Any) -> None:
        """When the sweep has finished, clear the phase label and reset PAD."""
        with self._lock:
            if not self._blocking or not self._done.is_set():
                return
            attempt.recording_phase_override = None
            reset = getattr(pad_buf, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass
            self._blocking = False

    def run_sequence(self, attempt: Any) -> bool:
        """Run the sweep on the calling thread. Never raises. Tests use this."""
        self._attempt = attempt
        return self._run_body()

    def _rng(self) -> random.SystemRandom:
        if self.rng is not None:
            return self.rng
        return random.SystemRandom()

    def _now(self) -> float:
        if self.clock is not None:
            return float(self.clock())
        return time.perf_counter()

    def _sleep_s(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self.sleep is not None:
            self.sleep(seconds)
            return
        time.sleep(seconds)

    def _stopped(self) -> bool:
        if self._abort.is_set():
            return True
        stop = self._stop
        return stop is not None and stop.is_set()

    def _event(self, name: str, **values: Any) -> None:
        from research_recording import observer_call

        rec = getattr(self._attempt, "recorder", None) if self._attempt is not None else None
        observer_call(rec, "event", name, **values)

    def _put(self, angle: int, runtime_ms: int) -> bool:
        runtime_ms = max(NECK_PROBE_RUNTIME_MS, int(runtime_ms))
        target = clamp_neck(angle)
        before = self._now()
        err: str | None = None
        ok = False
        try:
            ok, err, _body = put_neck_lr(self.client, target, runtime_ms=runtime_ms)
            ok = bool(ok)
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
        after = self._now()
        self._event(
            "neck_probe_put",
            perf_t=before,
            perf_t_before=before,
            perf_t_after=after,
            target_angle=target,
            runtime_ms=runtime_ms,
            ok=ok,
            error=err,
        )
        return ok

    def _return_center(self) -> None:
        if self._center_sent:
            return
        self._center_sent = True
        try:
            self._put(self.center, NECK_PROBE_RUNTIME_MS)
        except Exception:
            return

    def _poll(self) -> None:
        perf_t = self._now()
        angle: int | None = None
        err: str | None = None
        try:
            angle, err = read_neck_lr(self.client)
        except Exception as exc:
            angle, err = None, f"{type(exc).__name__}: {exc}"
        self._event(
            "neck_probe_readback",
            perf_t=perf_t,
            angle=angle,
            error=err,
            ok=err is None and angle is not None,
        )
        if err is not None or angle is None:
            raise NeckProbeServoError(err or "no NeckLR angle")

    def _wait(self, seconds: float) -> None:
        end = self._now() + float(seconds)
        while True:
            if self._stopped():
                raise NeckProbeServoError("stopped")
            self._poll()
            now = self._now()
            if now >= end:
                return
            self._sleep_s(min(NECK_PROBE_POLL_S, end - now))

    def _sequence(self) -> bool:
        self._center_sent = False
        plan = plan_neck_probe(self.center, self._rng())
        attach_neck_probe_meta(
            self._attempt,
            {"enabled": True, "amplitude": plan.amplitude, "sign": plan.sign},
        )
        self._event(
            "neck_probe_start",
            perf_t=self._now(),
            center=plan.center,
            target_angle=plan.target_angle,
            amplitude=plan.amplitude,
            sign=plan.sign,
            delay_s=plan.delay_s,
        )
        self._wait(plan.delay_s)
        if not self._put(plan.target_angle, NECK_PROBE_RUNTIME_MS):
            self._return_center()
            return False
        # Commanded move (1200 ms) finishes, then hold at the offset.
        self._wait((NECK_PROBE_RUNTIME_MS / 1000.0) + NECK_PROBE_HOLD_S)
        if self._stopped():
            self._return_center()
            return False
        self._center_sent = True
        if not self._put(self.center, NECK_PROBE_RUNTIME_MS):
            self._center_sent = False
            self._return_center()
            return False
        self._wait(NECK_PROBE_RUNTIME_MS / 1000.0)
        return True

    def _run_body(self) -> bool:
        ok = False
        try:
            ok = bool(self._sequence())
        except Exception:
            try:
                self._return_center()
            except Exception:
                pass
            ok = False
        finally:
            try:
                self._event("neck_probe_end", perf_t=self._now(), ok=bool(ok))
            except Exception:
                pass
            self._done.set()
        return ok
