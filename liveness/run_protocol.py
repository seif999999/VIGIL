"""One command per test type: runs passive -> random -> random_voice, N tries each.

Usage (from liveness/):
  .venv_auth\\Scripts\\python.exe run_protocol.py enroll
  .venv_auth\\Scripts\\python.exe run_protocol.py real
  .venv_auth\\Scripts\\python.exe run_protocol.py print
  .venv_auth\\Scripts\\python.exe run_protocol.py replay
  .venv_auth\\Scripts\\python.exe run_protocol.py replay_turn
  .venv_auth\\Scripts\\python.exe run_protocol.py unenrolled

Extra flags are passed to the runner (e.g. --lighting dim --distance 1m).
Verification logic is untouched; this only launches live_research_e2e_auth.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "live_research_e2e_auth.py"
MODES = ("passive", "random", "random_voice")

# test type -> (--label, --attack-type)
SCENARIOS: dict[str, tuple[str, str]] = {
    "real": ("REAL", "none"),
    "print": ("PRINT", "print"),
    "replay": ("SCREEN", "replay"),
    "replay_turn": ("SCREEN", "other"),
    "unenrolled": ("UNENROLLED", "unenrolled"),
    "photo_live_reader": ("PRINT", "photo_live_reader"),
    "replay_voice": ("SCREEN", "replay_voice"),
}


def build_cmd(
    scenario: str, mode: str, tries: int, participant: str, extra: list[str]
) -> list[str]:
    label, attack = SCENARIOS[scenario]
    return [
        sys.executable,
        str(RUNNER),
        "--mode", mode,
        "--label", label,
        "--attack-type", attack,
        "--participant", participant,
        "--max-attempts", str(tries),
        *extra,
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", choices=["enroll", *SCENARIOS])
    p.add_argument("--tries", type=int, default=5, help="tries per mode (default 5)")
    p.add_argument("--participant", default="P01")
    args, extra = p.parse_known_args(argv)

    if args.scenario == "enroll":
        print("\n=== ENROLL: press E in the window, then Q when done ===\n")
        enroll_mode = "random_voice"
        forwarded: list[str] = []
        idx = 0
        while idx < len(extra):
            token = extra[idx]
            if token == "--mode" and idx + 1 < len(extra):
                enroll_mode = extra[idx + 1]
                idx += 2
                continue
            forwarded.append(token)
            idx += 1
        cmd = [
            sys.executable,
            str(RUNNER),
            "--mode",
            enroll_mode,
            "--enrollment-only",
            *forwarded,
        ]
        return subprocess.call(cmd, cwd=HERE)

    for i, mode in enumerate(MODES, 1):
        print(
            f"\n=== {args.scenario.upper()} | mode {i}/3: {mode.upper()} | "
            f"{args.tries} tries (press R for next try) ==="
        )
        for s in range(5, 0, -1):
            print(f"  starting in {s}...", flush=True)
            time.sleep(1)
        rc = subprocess.call(
            build_cmd(args.scenario, mode, args.tries, args.participant, extra),
            cwd=HERE,
        )
        if rc == 10:
            print("[STOP] window closed - protocol stopped.")
            return 0
        if rc != 0:
            print(f"[STOP] runner exited with code {rc} in mode {mode}")
            return rc
    print(f"\n=== {args.scenario.upper()} done: 3 modes x {args.tries} tries ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
