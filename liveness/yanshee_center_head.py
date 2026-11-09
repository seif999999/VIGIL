#!/usr/bin/env python3
"""Center Yanshee NeckLR for manual mechanical calibration (silent, neck only)."""

from __future__ import annotations

import argparse
import json
import sys
import time

from session_shutdown import interruptible_sleep
from yanshee_http import YansheeHttpClient
from yanshee_neck_center import (
    DEFAULT_NECK_CENTER,
    NECK_RUNTIME_TOOL_MS,
    clamp_neck,
    put_neck_lr,
    read_neck_lr,
)


def _move_once(
    client: YansheeHttpClient,
    angle: int,
    *,
    runtime_ms: int,
) -> int:
    target = clamp_neck(angle)
    print(f"[SWEEP] target={target}", flush=True)
    ok, err, body = put_neck_lr(client, target, runtime_ms=runtime_ms)
    print(
        f"[SWEEP] PUT ok={ok} err={err!r} "
        f"body={json.dumps(body or {}, ensure_ascii=False)}",
        flush=True,
    )
    wait_s = runtime_ms / 1000.0 + 0.5
    interruptible_sleep(wait_s, None)
    after, read_err = read_neck_lr(client)
    print(f"[SWEEP] readback NeckLR={after} err={read_err!r}", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Slowly center Yanshee NeckLR (no other servos).")
    p.add_argument("--robot-ip", required=True, help="Robot IPv4 (required).")
    p.add_argument(
        "--angle",
        type=int,
        default=DEFAULT_NECK_CENTER,
        help=f"Target NeckLR angle (default {DEFAULT_NECK_CENTER}, clamped 45..135).",
    )
    p.add_argument(
        "--sweep",
        action="store_true",
        help="Move to 60°, 120°, then --angle (calibration sweep).",
    )
    args = p.parse_args(argv)
    ip = args.robot_ip.strip()
    print(f"robot_ip={ip}", flush=True)

    client = YansheeHttpClient(ip)
    try:
        client.require_battery_reachable()
    except RuntimeError as exc:
        print(f"[ERROR] API unreachable: {exc}", file=sys.stderr)
        return 1

    if args.sweep:
        exit_code = 0
        for angle in (60, 120, int(args.angle)):
            rc = _move_once(client, angle, runtime_ms=NECK_RUNTIME_TOOL_MS)
            exit_code = max(exit_code, rc)
        return exit_code

    before, err = read_neck_lr(client)
    if err:
        print(f"[WARN] NeckLR read (info): {err}", file=sys.stderr)
    print(f"NeckLR before={before}", flush=True)

    return _move_once(client, int(args.angle), runtime_ms=NECK_RUNTIME_TOOL_MS)


if __name__ == "__main__":
    sys.exit(main())
