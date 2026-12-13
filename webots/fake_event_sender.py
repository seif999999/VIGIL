"""Replay scripted VIGIL decision events to the Webots listener (no webcam needed).

Acts exactly like liveness/webots_decision_sender.py: TCP *client* connecting to
the controller (default 127.0.0.1:5020), newline-delimited JSON.

  python fake_event_sender.py --scenario genuine_accept
  python fake_event_sender.py --scenario all --delay 2.0
  python fake_event_sender.py --list
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Iterable

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5020
L, R = "LOOK_LEFT", "LOOK_RIGHT"


def _attempt_id() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# Each scenario yields (event_name, fields, pause_after_s_multiplier).
Step = tuple[str, dict, float]


def genuine_accept(aid: str) -> Iterable[Step]:
    yield "attempt_start", {"mode": "challenge", "c1_steps": 1, "label": "REAL"}, 3.0
    yield "decision", {"decision": "ACCEPT", "reason": "joint_confident_real_and_match",
                       "final": True, "deny_kind": "", "matched_id": "Seif"}, 0.2
    yield "attempt_end", {"final_decision": "ACCEPT", "deny_kind": "", "duration_s": 5.3}, 4.0


def spoof_deny(aid: str) -> Iterable[Step]:
    yield "attempt_start", {"mode": "challenge", "c1_steps": 1, "label": "PRINT"}, 3.0
    yield "decision", {"decision": "DENY", "reason": "pad_spoof", "final": True,
                       "deny_kind": "spoof"}, 0.2
    yield "attempt_end", {"final_decision": "DENY", "deny_kind": "spoof", "duration_s": 5.1}, 4.0


def uncertain_challenge_accept(aid: str) -> Iterable[Step]:
    seq = [L, R]
    yield "attempt_start", {"mode": "challenge", "c1_steps": 2, "label": "REAL"}, 3.0
    yield "decision", {"decision": "CHALLENGE1_REQUIRED", "final": False,
                       "reason": "joint_uncertain_pad_uncertain_identity_match"}, 1.5
    yield "challenge_prompt", {"step": 0, "steps": 2, "direction": seq[0], "sequence": seq}, 3.0
    yield "challenge_prompt", {"step": 1, "steps": 2, "direction": seq[1], "sequence": seq}, 3.0
    yield "challenge_result", {"passed": True, "fail_reason": "NONE", "sequence": seq}, 3.0
    yield "decision", {"decision": "ACCEPT", "reason": "post_c1_pad_real_and_match",
                       "final": True, "matched_id": "Seif"}, 0.2
    yield "attempt_end", {"final_decision": "ACCEPT", "duration_s": 24.0}, 4.0


def retry_deny(aid: str) -> Iterable[Step]:
    yield "attempt_start", {"mode": "challenge", "c1_steps": 1, "label": "UNENROLLED"}, 2.0
    yield "decision", {"decision": "RETRY", "reason": "pad_invalid_retry", "final": False,
                       "retries": 1}, 3.5
    yield "decision", {"decision": "RETRY", "reason": "pad_invalid_retry", "final": False,
                       "retries": 2}, 3.5
    yield "decision", {"decision": "DENY", "reason": "pad_invalid_retries_exhausted",
                       "final": True, "deny_kind": "no_face"}, 0.2
    yield "attempt_end", {"final_decision": "DENY", "deny_kind": "no_face", "duration_s": 14.0}, 4.0


SCENARIOS: dict[str, Callable[[str], Iterable[Step]]] = {
    "genuine_accept": genuine_accept,
    "spoof_deny": spoof_deny,
    "uncertain_challenge_accept": uncertain_challenge_accept,
    "retry_deny": retry_deny,
}


def encode(seq: int, event: str, aid: str, fields: dict) -> bytes:
    payload = {
        "v": 1,
        "seq": seq,
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        "attempt_id": aid,
        **fields,
    }
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def run(host: str, port: int, names: list[str], delay: float,
        send=None, sleep=time.sleep) -> int:
    """Connect (unless ``send`` is injected) and replay the scenarios."""
    sock = None
    if send is None:
        try:
            sock = socket.create_connection((host, port), timeout=3.0)
        except OSError as exc:
            print(f"cannot connect to {host}:{port}: {exc}\n"
                  "Start Webots (world loaded, Play pressed) first.", file=sys.stderr)
            return 2
        send = sock.sendall
    seq = 0
    try:
        for name in names:
            aid = _attempt_id()
            print(f"--- scenario: {name}")
            for event, fields, pause in SCENARIOS[name](aid):
                seq += 1
                send(encode(seq, event, aid, fields))
                print(f"  sent {event:17s} {json.dumps(fields)[:90]}")
                sleep(pause * delay)
    finally:
        if sock is not None:
            sock.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--scenario", default="all", help="name, 'all', or comma list")
    p.add_argument("--delay", type=float, default=1.0,
                   help="time scale for pauses (1.0 = ~3s per screen; 0.3 = fast)")
    p.add_argument("--list", action="store_true", help="list scenarios and exit")
    a = p.parse_args(argv)
    if a.list:
        print("\n".join(SCENARIOS))
        return 0
    names = list(SCENARIOS) if a.scenario == "all" else [s.strip() for s in a.scenario.split(",")]
    bad = [n for n in names if n not in SCENARIOS]
    if bad:
        p.error(f"unknown scenario(s): {', '.join(bad)} (see --list)")
    return run(a.host, a.port, names, a.delay)


if __name__ == "__main__":
    raise SystemExit(main())
