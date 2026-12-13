"""Glue between the research runner, the CSV logger and the Webots sender.

Holds the *per-attempt* counters (windows, retries, duration) that the
runner's AttemptState does not keep reliably, and turns runner events into
(a) at most one CSV row per attempt and (b) JSON events for the robot.

Every public method is exception-safe: telemetry must never break an auth
attempt. No thresholds or decisions are made here - it only observes.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from attempt_logger import (
    FINAL_INCOMPLETE,
    AttemptLogger,
    classify_deny_kind,
    record_from_attempt,
)
from webots_decision_sender import (
    EVENT_ATTEMPT_END,
    EVENT_ATTEMPT_START,
    EVENT_CHALLENGE_PROMPT,
    EVENT_CHALLENGE_RESULT,
    EVENT_DECISION,
    EVENT_ENROLL_END,
    EVENT_ENROLL_PROGRESS,
    EVENT_ENROLL_START,
    WebotsDecisionSender,
)

_ENROLL_EVENTS = frozenset(
    {EVENT_ENROLL_START, EVENT_ENROLL_PROGRESS, EVENT_ENROLL_END}
)

_FINAL = {"ACCEPT", "DENY", "CHALLENGE2_UNAVAILABLE"}


def _val(x: Any) -> str:
    return "" if x is None else str(getattr(x, "value", x))


class AttemptTelemetry:
    def __init__(
        self,
        *,
        mode: str = "challenge",
        c1_steps: int | None = 1,
        label: str = "",
        sender: WebotsDecisionSender | None = None,
        logger: AttemptLogger | None = None,
        voice: Any | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.mode = mode
        self.c1_steps = None if c1_steps is None else int(c1_steps)
        self.label = label
        self.sender = sender
        self.logger = logger
        self.voice = voice
        self._clock = clock
        self._reset_counters()
        self.active = False
        self._event_hold = False

    # -- counters -----------------------------------------------------------
    def _reset_counters(self) -> None:
        self.windows = 0
        self.retries = 0
        self.c1_sequence: tuple[Any, ...] = ()
        self.c1_result = ""
        self._t0 = self._clock()
        self._finished = False

    def hold_events(self) -> None:
        """Suppress Webots/CSV final events during live enrollment."""
        self._event_hold = True

    def release_events(self) -> None:
        self._event_hold = False

    def _emit(self, event: str, attempt: Any, **fields: Any) -> None:
        if self._event_hold and event not in _ENROLL_EVENTS:
            return
        if self.sender is None:
            return
        try:
            self.sender.emit(
                event, attempt_id=str(getattr(attempt, "attempt_id", "")), **fields
            )
        except Exception:  # noqa: BLE001
            pass

    @property
    def webots_connected(self) -> bool:
        return bool(self.sender is not None and self.sender.connected)

    # -- lifecycle ----------------------------------------------------------
    def start(self, attempt: Any) -> None:
        """Begin a new attempt (session start and after every reset)."""
        try:
            self._reset_counters()
            self.active = True
            self._emit(
                EVENT_ATTEMPT_START,
                attempt,
                mode=self.mode,
                c1_steps=self.c1_steps,
                label=self.label,
            )
            if self.voice is not None:
                self.voice.on_attempt_start(attempt)
        except Exception:  # noqa: BLE001
            pass

    def abandon(self, attempt: Any, reason: str = "abandoned") -> None:
        """Attempt ended without a final decision (R pressed / session quit)."""
        if self._event_hold:
            return
        if self.active and not self._finished:
            if self.voice is not None:
                self.voice.on_attempt_abandon(attempt)
            self._finish(attempt, FINAL_INCOMPLETE, reason)

    # -- non-final events ---------------------------------------------------
    def on_route(self, attempt: Any, route: Any) -> None:
        """Called after every PAD window routing (final or not)."""
        if self._event_hold:
            return
        try:
            if self.voice is not None:
                self.voice.on_route(attempt, route)
            self.windows += 1
            decision = _val(route.decision)
            if decision in _FINAL:
                self._finish(attempt, decision, str(route.reason))
                return
            if decision == "RETRY":
                self.retries += 1
            if decision in ("RETRY", "CHALLENGE1_REQUIRED", "CHALLENGE2_REQUIRED"):
                self._emit(
                    EVENT_DECISION,
                    attempt,
                    decision=decision,
                    reason=str(route.reason),
                    final=False,
                    retries=self.retries,
                    pad_state=_val(getattr(route, "pad_state", "")),
                    identity_state=_val(getattr(route, "identity_state", "")),
                )
        except Exception:  # noqa: BLE001
            pass

    def on_challenge2_result(self, attempt: Any, result: Any) -> None:
        """Record C2 diagnostics and reuse the existing final voice/log path."""
        self._emit(EVENT_CHALLENGE_RESULT, attempt, challenge=2,
                   passed=bool(result.passed), fail_reason=str(result.fail_reason),
                   **result.log_fields())
        self.ensure_finished(attempt)

    def on_challenge_prompt(
        self,
        attempt: Any,
        step_index: int,
        n_steps: int,
        direction: Any,
        sequence: Sequence[Any],
    ) -> None:
        try:
            self.c1_sequence = tuple(sequence)
            self._emit(
                EVENT_CHALLENGE_PROMPT,
                attempt,
                step=int(step_index),
                steps=int(n_steps),
                direction=_val(direction),
                sequence=[_val(d) for d in sequence],
            )
        except Exception:  # noqa: BLE001
            pass

    def on_challenge_result(
        self, attempt: Any, *, passed: bool, fail_reason: str, sequence: Sequence[Any]
    ) -> None:
        try:
            self.c1_sequence = tuple(sequence) or self.c1_sequence
            self.c1_result = "PASS" if passed else f"FAIL:{fail_reason}"
            self._emit(
                EVENT_CHALLENGE_RESULT,
                attempt,
                passed=bool(passed),
                fail_reason=fail_reason,
                sequence=[_val(d) for d in self.c1_sequence],
            )
        except Exception:  # noqa: BLE001
            pass

    def on_enroll_start(self, attempt: Any, *, identity: str = "") -> None:
        try:
            self._emit(EVENT_ENROLL_START, attempt, identity=str(identity or ""))
        except Exception:  # noqa: BLE001
            pass

    def on_enroll_progress(
        self, attempt: Any, count: int, target: int, hint: str = ""
    ) -> None:
        try:
            self._emit(
                EVENT_ENROLL_PROGRESS,
                attempt,
                count=int(count),
                target=int(target),
                hint=str(hint or ""),
            )
        except Exception:  # noqa: BLE001
            pass

    def on_enroll_end(self, attempt: Any, *, ok: bool, reason: str = "") -> None:
        try:
            self._emit(
                EVENT_ENROLL_END,
                attempt,
                ok=bool(ok),
                reason=str(reason or ""),
            )
        except Exception:  # noqa: BLE001
            pass

    # -- final --------------------------------------------------------------
    def ensure_finished(self, attempt: Any) -> None:
        """Safety net for terminal phases that bypass ``on_route``."""
        if self._event_hold:
            return
        try:
            if self.active and not self._finished:
                decision = _val(getattr(attempt, "last_decision", ""))
                if decision in _FINAL:
                    self._finish(
                        attempt, decision, str(getattr(attempt, "last_reason", ""))
                    )
        except Exception:  # noqa: BLE001
            pass

    def _finish(self, attempt: Any, final_decision: str, reason: str) -> None:
        if self._event_hold:
            return
        try:
            self._finished = True
            duration = self._clock() - self._t0
            if self.voice is not None:
                self.voice.on_final(attempt, final_decision, reason)
            deny_kind = classify_deny_kind(final_decision, reason)
            ident = getattr(attempt, "identity", None)
            self._emit(
                EVENT_DECISION,
                attempt,
                decision=final_decision,
                reason=reason,
                final=True,
                deny_kind=deny_kind,
                retries=self.retries,
                pad_state=str(getattr(attempt, "pad_state", "") or ""),
                identity_state=_val(getattr(ident, "state", None)),
                matched_id=getattr(ident, "best_identity", None) or "",
            )
            self._emit(
                EVENT_ATTEMPT_END,
                attempt,
                final_decision=final_decision,
                reason=reason,
                deny_kind=deny_kind,
                duration_s=round(duration, 2),
            )
            if self.logger is not None:
                # Events are sent asynchronously: give the worker a brief,
                # bounded chance to connect so webots_connected is truthful.
                flush = getattr(self.sender, "flush", None)
                if callable(flush):
                    flush(0.25)
                rec = record_from_attempt(
                    attempt,
                    mode=self.mode,
                    c1_steps=self.c1_steps,
                    c1_sequence=self.c1_sequence,
                    c1_result=self.c1_result,
                    retries=self.retries,
                    windows=self.windows,
                    duration_s=duration,
                    webots_connected=self.webots_connected,
                    scenario_label=self.label,
                    final_decision=final_decision,
                    reason=reason,
                )
                self.logger.write(rec)
            self._write_session_jsonl(attempt, final_decision, reason, duration)
        except Exception:  # noqa: BLE001
            pass

    def _write_session_jsonl(
        self, attempt: Any, final_decision: str, reason: str, duration_s: float
    ) -> None:
        if getattr(attempt, "defer_session_jsonl", False):
            return
        sid = str(getattr(attempt, "session_id", "") or "")
        if sid and getattr(attempt, "session_row_written_for", "") == sid:
            return  # 12-14: row already flushed by the runner (reset path); no duplicate
        logger = getattr(attempt, "session_logger", None)
        if logger is None:
            return
        try:
            attempt.time_to_decision_ms = round(float(duration_s) * 1000.0, 1)
            ident = getattr(attempt, "identity", None)
            if ident is not None and getattr(ident, "median_distance", None) is not None:
                attempt.identity_median_l2 = float(ident.median_distance)
            attempt.session_total_ms = round(
                (self._clock() - float(getattr(attempt, "session_start_perf", self._t0)))
                * 1000.0,
                1,
            )
            timeouts = int(getattr(attempt, "timeout_count", 0))
            logger.write_attempt(
                attempt,
                mode=self.mode,
                final_decision=final_decision,
                reason=reason,
                retries=self.retries,
                timeouts=timeouts,
                c1_step_results=getattr(attempt, "c1_step_results", None),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] session jsonl write failed: {exc}", flush=True)
