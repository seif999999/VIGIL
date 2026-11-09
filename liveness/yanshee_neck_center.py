"""Yanshee NeckLR centering (read-only motion checks; never servos/mode program)."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from session_camera import is_robot_camera, require_robot_ip
from session_shutdown import interruptible_sleep
from yanshee_http import (
    YansheeHttpClient,
    format_request_failure,
    parse_battery_percent_json,
)

NECK_SERVO = "NeckLR"
NECK_ANGLE_MIN = 45
NECK_ANGLE_MAX = 135
DEFAULT_NECK_CENTER = 90
NECK_TOLERANCE_DEG = 2
NECK_POLL_INTERVAL_S = 0.3
NECK_WAIT_REACHED_S = 4.0
NECK_SETTLE_AFTER_S = 0.5
NECK_RUNTIME_TOOL_MS = 1200
NECK_RUNTIME_RUNNER_MS = 1200
NECK_MOTION_MIN_BATTERY_PCT = 35.0

MOTION_PROBE_PATHS = (
    "servos/mode",
    "servos/play",
    "servos/motion",
)


def clamp_neck(angle: float | int) -> int:
    return max(NECK_ANGLE_MIN, min(NECK_ANGLE_MAX, int(round(float(angle)))))


def _parse_neck_lr(data: Any) -> int | None:
    if not isinstance(data, dict):
        return None
    for key in ("data", "angles", "angle"):
        block = data.get(key)
        if isinstance(block, dict) and NECK_SERVO in block:
            try:
                return int(block[NECK_SERVO])
            except (TypeError, ValueError):
                continue
        if key == "angle" and NECK_SERVO in data:
            try:
                return int(data[NECK_SERVO])
            except (TypeError, ValueError):
                continue
    if NECK_SERVO in data:
        try:
            return int(data[NECK_SERVO])
        except (TypeError, ValueError):
            return None
    return None


def read_neck_lr(client: YansheeHttpClient) -> tuple[int | None, str | None]:
    resp, err = client.request_ex(
        "GET",
        "servos/angles",
        params={"names": NECK_SERVO},
        timeout=5.0,
    )
    url = client.url_for("servos/angles")
    if err is not None:
        return None, err
    assert resp is not None
    if not resp.ok:
        return None, format_request_failure(url, resp=resp)
    from yanshee_http import _safe_json_text

    angle = _parse_neck_lr(_safe_json_text(resp.content))
    if angle is None:
        body = resp.content.decode("utf-8", errors="replace")[:200]
        return None, f"url={url} status={resp.status_code} body={body!r} (no NeckLR)"
    return clamp_neck(angle), None


def motion_reported_running(client: YansheeHttpClient) -> tuple[bool, str | None]:
    for path in MOTION_PROBE_PATHS:
        resp, err = client.request_ex("GET", path, timeout=3.0)
        if err is not None or resp is None or not resp.ok:
            continue
        from yanshee_http import _safe_json_text

        data = _safe_json_text(resp.content)
        if not isinstance(data, dict):
            continue
        for key in ("state", "status", "mode", "play", "running"):
            if key not in data:
                continue
            val = str(data[key]).lower()
            if val in ("run", "running", "play", "playing", "busy", "1", "true"):
                return True, f"{path}={val}"
    return False, None


def battery_percent(client: YansheeHttpClient) -> tuple[float | None, str | None]:
    resp, err = client.request_ex("GET", "devices/battery", timeout=5.0)
    url = client.url_for("devices/battery")
    if err is not None:
        return None, err
    assert resp is not None
    if not resp.ok:
        return None, format_request_failure(url, resp=resp)
    from yanshee_http import _safe_json_text

    data = _safe_json_text(resp.content)
    if isinstance(data, dict) and data.get("code") == 0:
        pct = parse_battery_percent_json(data)
        if pct is not None:
            return pct, None
    body = resp.content.decode("utf-8", errors="replace")[:200]
    return None, f"url={url} status={resp.status_code} body={body!r}"


def _head_log(current: int | None, target: int, action: str) -> None:
    cur = "?" if current is None else str(int(current))
    print(
        f"[HEAD] current={cur} target={int(target)} action={action}",
        file=sys.stderr,
    )


def put_neck_lr(
    client: YansheeHttpClient,
    angle: int,
    *,
    runtime_ms: int,
) -> tuple[bool, str | None]:
    runtime_ms = max(800, min(4000, int(runtime_ms)))
    target = clamp_neck(angle)
    payload = {"angles": {NECK_SERVO: target}, "runtime": runtime_ms}
    resp, err = client.request_ex(
        "PUT",
        "servos/angles",
        json=payload,
        timeout=8.0,
    )
    url = client.url_for("servos/angles")
    if err is not None:
        return False, err
    assert resp is not None
    if resp.ok:
        return True, None
    return False, format_request_failure(url, resp=resp)


def wait_neck_reached(
    client: YansheeHttpClient,
    target: int,
    *,
    tolerance: float = NECK_TOLERANCE_DEG,
    timeout_s: float = NECK_WAIT_REACHED_S,
    poll_s: float = NECK_POLL_INTERVAL_S,
    stop: threading.Event | None = None,
) -> tuple[bool, int | None, str | None]:
    deadline = time.time() + timeout_s
    last: int | None = None
    err_last: str | None = None
    while time.time() < deadline:
        if stop is not None and stop.is_set():
            return False, last, "stopped"
        cur, err = read_neck_lr(client)
        if err is not None:
            err_last = err
        elif cur is not None:
            last = cur
            if abs(cur - target) <= tolerance:
                return True, cur, None
        if interruptible_sleep(poll_s, stop):
            return False, last, err_last or "stopped"
    return False, last, err_last


def center_neck(
    client: YansheeHttpClient,
    *,
    target: int = DEFAULT_NECK_CENTER,
    runtime_ms: int = NECK_RUNTIME_RUNNER_MS,
    settle_s: float = NECK_SETTLE_AFTER_S,
    skip_if_busy: bool = True,
    min_battery_pct: float = NECK_MOTION_MIN_BATTERY_PCT,
    stop: threading.Event | None = None,
) -> dict[str, Any]:
    """Move NeckLR to ``target`` when needed; failures are logged, never raised."""
    out: dict[str, Any] = {
        "target": clamp_neck(target),
        "moved": False,
        "skipped": False,
        "skip_reason": "",
    }
    tgt = out["target"]

    pct, bat_err = battery_percent(client)
    out["battery_percent"] = pct
    if pct is not None and pct < min_battery_pct:
        out["skipped"] = True
        out["skip_reason"] = f"battery={pct:.0f}%<{min_battery_pct:.0f}%"
        print(f"[WARN] Neck center skipped: {out['skip_reason']}", file=sys.stderr)
        _head_log(None, tgt, f"skipped({out['skip_reason']})")
        return out
    if bat_err is not None:
        print(f"[WARN] Neck center battery read failed: {bat_err}", file=sys.stderr)

    before, read_err = read_neck_lr(client)
    out["before"] = before
    if read_err is not None:
        out["skipped"] = True
        out["skip_reason"] = f"read_failed: {read_err}"
        print(f"[WARN] Neck center skipped: {read_err}", file=sys.stderr)
        _head_log(None, tgt, f"skipped({out['skip_reason']})")
        return out
    if before is not None and abs(before - tgt) <= NECK_TOLERANCE_DEG:
        out["after"] = before
        _head_log(before, tgt, "already_centered")
        return out

    if skip_if_busy:
        busy, why = motion_reported_running(client)
        out["motion_busy"] = busy
        if busy:
            out["skipped"] = True
            out["skip_reason"] = f"motion_running ({why})"
            print(f"[WARN] Neck center skipped: {out['skip_reason']}", file=sys.stderr)
            _head_log(before, tgt, f"skipped({out['skip_reason']})")
            return out

    ok, put_err = put_neck_lr(client, tgt, runtime_ms=runtime_ms)
    if not ok:
        out["skipped"] = True
        out["skip_reason"] = put_err or "put_failed"
        print(f"[WARN] Neck center PUT failed: {out['skip_reason']}", file=sys.stderr)
        _head_log(before, tgt, f"skipped({out['skip_reason']})")
        return out

    reached, after, wait_err = wait_neck_reached(client, tgt, stop=stop)
    out["moved"] = True
    out["reached"] = reached
    out["after"] = after
    if wait_err:
        out["wait_note"] = wait_err
    if settle_s > 0:
        interruptible_sleep(settle_s, stop)
    _head_log(after if after is not None else before, tgt, "moved")
    return out


@dataclass
class YansheeNeckCenter:
    client: YansheeHttpClient
    target: int = DEFAULT_NECK_CENTER
    enabled: bool = True
    _centered_attempts: set[str] = field(default_factory=set)

    @classmethod
    def maybe_create(cls, args: argparse.Namespace) -> YansheeNeckCenter | None:
        if not is_robot_camera(getattr(args, "camera", 0)):
            return None
        if bool(getattr(args, "no_robot_center_head", False)):
            return None
        ip = require_robot_ip(args, context="robot neck center")
        target = int(getattr(args, "robot_neck_center", DEFAULT_NECK_CENTER))
        return cls(YansheeHttpClient(ip), target=target, enabled=True)

    def before_attempt_start(
        self,
        attempt: Any,
        *,
        telemetry_hold: bool = False,
    ) -> None:
        if not self.enabled:
            return
        if telemetry_hold:
            return
        phase = getattr(getattr(attempt, "phase", None), "value", None)
        if phase in ("CHALLENGE1_RUNNING",):
            return
        aid = str(getattr(attempt, "attempt_id", "") or "")
        if not aid or aid in self._centered_attempts:
            return
        self._centered_attempts.add(aid)
        center_neck(
            self.client,
            target=self.target,
            stop=getattr(self, "_stop_event", None),
        )
