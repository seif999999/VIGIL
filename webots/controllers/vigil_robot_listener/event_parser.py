"""Pure (Webots-free) logic for the VIGIL robot listener.

Input : newline-delimited JSON events from liveness/webots_decision_sender.py
Output: a RobotState describing body colour + display text.

No sockets, no Webots imports - unit-testable with plain ``python``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

MAX_LINE_BYTES = 64 * 1024

KNOWN_EVENTS = (
    "attempt_start",
    "decision",
    "challenge_prompt",
    "challenge_result",
    "attempt_end",
    "enroll_start",
    "enroll_progress",
    "enroll_end",
)

RETRY_DISPLAY_S = 2.5  # "TRY AGAIN" shows this long, then back to "Checking..."

# Body colours (r, g, b in 0..1).
COL_IDLE = (0.45, 0.52, 0.62)  # blue-grey
COL_CHECKING = (0.15, 0.45, 0.75)  # blue
COL_CHALLENGE = (1.00, 0.55, 0.00)  # orange
COL_RETRY = (1.00, 0.85, 0.00)  # yellow
COL_ACCEPT = (0.10, 0.75, 0.20)  # green
COL_DENY = (0.85, 0.10, 0.10)  # red
COL_ENROLLING = (0.55, 0.28, 0.72)  # purple (enrollment only)
COL_ENROLLED = (0.28, 0.62, 0.55)  # teal (enrollment success)

WHITE = (1.0, 1.0, 1.0)
DARK = (0.1, 0.1, 0.1)

_DIR_WORD = {
    "LOOK_LEFT": "LEFT",
    "LOOK_RIGHT": "RIGHT",
    "LOOK_UP": "UP",
    "LOOK_DOWN": "DOWN",
}


# ---------------------------------------------------------------- framing ----
class LineBuffer:
    """Accumulates bytes, yields complete lines (handles partial reads)."""

    def __init__(self, max_line_bytes: int = MAX_LINE_BYTES) -> None:
        self._buf = bytearray()
        self._max = int(max_line_bytes)
        self._discarding = False
        self.overlong_dropped = 0

    def feed(self, data: bytes) -> list[str]:
        lines: list[str] = []
        for b in data:
            if b == 0x0A:  # \n
                if self._discarding:
                    self._discarding = False
                elif self._buf:
                    lines.append(self._buf.decode("utf-8", errors="replace"))
                self._buf.clear()
            elif not self._discarding:
                self._buf.append(b)
                if len(self._buf) > self._max:
                    self._buf.clear()
                    self._discarding = True  # drop the rest of this line
                    self.overlong_dropped += 1
        return lines

    def reset(self) -> None:
        self._buf.clear()
        self._discarding = False


# ---------------------------------------------------------------- parsing ----
@dataclass(frozen=True)
class ParseResult:
    event: Optional[dict[str, Any]]
    error: Optional[str]

    @property
    def ok(self) -> bool:
        return self.event is not None


def parse_line(line: str) -> ParseResult:
    """Parse one JSON line. Never raises; unknown/malformed -> error string."""
    text = (line or "").strip()
    if not text:
        return ParseResult(None, "empty line")
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return ParseResult(None, f"malformed JSON: {exc}")
    if not isinstance(obj, dict):
        return ParseResult(None, "JSON is not an object")
    name = obj.get("event")
    if not isinstance(name, str):
        return ParseResult(None, "missing 'event' string")
    if name not in KNOWN_EVENTS:
        return ParseResult(None, f"unknown event {name!r}")
    return ParseResult(obj, None)


# ------------------------------------------------------------------ state ----
@dataclass(frozen=True)
class Segment:
    text: str
    style: str = "normal"  # normal | current | dim


@dataclass(frozen=True)
class RobotState:
    kind: str  # idle|checking|challenge|retry|accept|deny|enrolling|enrolled|enroll_retry
    body_rgb: tuple[float, float, float]
    bg_rgb: tuple[float, float, float]
    fg_rgb: tuple[float, float, float]
    lines: tuple[tuple[Segment, ...], ...]
    since: float = 0.0
    attempt_id: str = ""


def _simple(kind, color, text, *, fg=WHITE, since=0.0, attempt_id="") -> RobotState:
    return RobotState(
        kind=kind,
        body_rgb=color,
        bg_rgb=color,
        fg_rgb=fg,
        lines=((Segment(text, "current"),),),
        since=since,
        attempt_id=attempt_id,
    )


def idle_state(since: float = 0.0) -> RobotState:
    return _simple("idle", COL_IDLE, "READY", since=since)


def checking_state(since: float, attempt_id: str = "") -> RobotState:
    return _simple("checking", COL_CHECKING, "Checking...", since=since, attempt_id=attempt_id)


def challenge_state(
    sequence: list[str], step: int, since: float, attempt_id: str = ""
) -> RobotState:
    """Orange screen: 'Look LEFT, then RIGHT' with the current step highlighted."""
    words = [_DIR_WORD.get(str(d), str(d).replace("LOOK_", "")) for d in sequence]
    if not words:
        words = ["?"]
    step = max(0, min(int(step), len(words) - 1))

    def style(i: int) -> str:
        return "current" if i == step else "dim"

    if len(words) == 1:
        lines = ((Segment("Look ", "dim"), Segment(words[0], "current")),)
    else:
        lines = (
            (Segment("Look ", "dim"), Segment(words[0] + ",", style(0))),
            (Segment("then ", "dim"), Segment(words[1], style(1))),
        )
        for w in words[2:]:  # not used today (max 2 steps); keep it visible
            lines += ((Segment("then ", "dim"), Segment(w, "dim")),)
    return RobotState(
        kind="challenge",
        body_rgb=COL_CHALLENGE,
        bg_rgb=COL_CHALLENGE,
        fg_rgb=WHITE,
        lines=lines,
        since=since,
        attempt_id=attempt_id,
    )


def reduce(state: RobotState, event: dict[str, Any], now: float) -> RobotState:
    """Next state for a parsed event. Pure; unknown payloads leave state as is."""
    name = event.get("event")
    aid = str(event.get("attempt_id", "") or state.attempt_id)

    if name == "attempt_start":
        return checking_state(now, aid)

    if name == "decision":
        decision = str(event.get("decision", "")).upper()
        final = bool(event.get("final", False))
        if decision == "ACCEPT" and final:
            return _simple("accept", COL_ACCEPT, "ACCESS GRANTED", since=now, attempt_id=aid)
        if decision in ("DENY", "CHALLENGE2_UNAVAILABLE") and final:
            return _simple("deny", COL_DENY, "DENIED", since=now, attempt_id=aid)
        if decision == "INCOMPLETE":
            return idle_state(now)  # attempt abandoned (reset / quit)
        if decision == "RETRY":
            return _simple(
                "retry", COL_RETRY, "TRY AGAIN", fg=DARK, since=now, attempt_id=aid
            )
        if decision == "CHALLENGE1_REQUIRED":
            # Orange immediately; the real sequence arrives with challenge_prompt.
            return RobotState(
                kind="challenge",
                body_rgb=COL_CHALLENGE,
                bg_rgb=COL_CHALLENGE,
                fg_rgb=WHITE,
                lines=((Segment("Checking...", "current"),),),
                since=now,
                attempt_id=aid,
            )
        return state

    if name == "challenge_prompt":
        seq = event.get("sequence")
        if not isinstance(seq, list) or not seq:
            seq = [event.get("direction", "")]
        try:
            step = int(event.get("step", 0))
        except (TypeError, ValueError):
            step = 0
        return challenge_state([str(s) for s in seq], step, now, aid)

    if name == "challenge_result":
        if bool(event.get("passed", False)):
            return checking_state(now, aid)  # fresh PAD window follows
        return state  # a final DENY follows immediately

    if name == "attempt_end":
        # Final screens persist until the next attempt_start. Only an abandoned
        # attempt (no final decision shown) returns to idle.
        if state.kind in ("accept", "deny", "enrolled"):
            return state
        if str(event.get("final_decision", "")).upper() == "INCOMPLETE":
            return idle_state(now)
        return state

    if name == "enroll_start":
        return _simple(
            "enrolling", COL_ENROLLING, "ENROLLING", since=now, attempt_id=aid
        )

    if name == "enroll_progress":
        try:
            count = int(event.get("count", 0))
            target = int(event.get("target", 0))
        except (TypeError, ValueError):
            count, target = 0, 0
        label = "ENROLLING"
        if target > 0:
            label = f"ENROLLING {count}/{target}"
        return _simple(
            "enrolling", COL_ENROLLING, label, since=now, attempt_id=aid
        )

    if name == "enroll_end":
        if bool(event.get("ok", False)):
            return _simple(
                "enrolled", COL_ENROLLED, "ENROLLED", since=now, attempt_id=aid
            )
        return _simple(
            "enroll_retry", COL_ENROLLING, "TRY AGAIN", since=now, attempt_id=aid
        )

    return state


def tick(state: RobotState, now: float) -> RobotState:
    """Time-based transitions: TRY AGAIN reverts to Checking after a moment."""
    if state.kind == "retry" and now - state.since >= RETRY_DISPLAY_S:
        return checking_state(now, state.attempt_id)
    return state
