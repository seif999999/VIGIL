#!/usr/bin/env python3
"""Center Yanshee NeckLR for manual mechanical calibration (silent, neck only)."""

from __future__ import annotations

import argparse
import json
import sys

from yanshee_http import YansheeHttpClient
from yanshee_neck_center import (
    DEFAULT_NECK_CENTER,
    NECK_RUNTIME_TOOL_MS,
    center_neck,
    read_neck_lr,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Slowly center Yanshee NeckLR (no other servos).")
    p.add_argument("--robot-ip", required=True, help="Robot IPv4 (required).")
    p.add_argument(
        "--angle",
        type=int,
        default=DEFAULT_NECK_CENTER,
        help=f"Target NeckLR angle (default {DEFAULT_NECK_CENTER}, clamped 45..135).",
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

    before, err = read_neck_lr(client)
    if err:
        print(f"[ERROR] NeckLR read failed: {err}", file=sys.stderr)
        return 1
    print(f"NeckLR before={before}", flush=True)

    summary = center_neck(
        client,
        target=int(args.angle),
        runtime_ms=NECK_RUNTIME_TOOL_MS,
        settle_s=0.0,
    )
    after, err2 = read_neck_lr(client)
    if after is None and summary.get("after") is not None:
        after = summary.get("after")
    print(f"NeckLR after={after}", flush=True)
    if err2 and after is None:
        print(f"[WARN] Final read: {err2}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
