#!/usr/bin/env python3
"""Non-invasive Yanshee robot reachability probe (HTTP API only, no YanAPI).

Opens resources it creates, restores LED state, and prints a JSON summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import requests

DEFAULT_RESOLUTION = "640x480"
ALT_RESOLUTION = "320x240"
STREAM_READ_SECONDS = 15.0
TTS_PHRASE = "VIGIL probe test."
TTS_IDLE_TIMEOUT_S = 60.0
TTS_POLL_INTERVAL_S = 0.25
HTTP_TIMEOUT_S = 8.0
MJPEG_PROBE_TIMEOUT_S = 3.0
NECK_CENTER = 90
NECK_MOTION_SEQUENCE = (90, 80, 100, 90)
NECK_RUNTIME_MS = 800
NECK_MIN = 15
NECK_MAX = 165
MOTION_MIN_BATTERY_PCT = 35.0

MJPEG_PATH_CANDIDATES = (
    "stream.mjpg",
    "stream.mjpeg",
    "mjpeg",
    "video.mjpg",
)


@dataclass
class ProbeState:
    robot_ip: str
    force: bool
    allow_motion: bool
    api_base: str = field(init=False)
    stream_opened_by_probe: bool = False
    initial_button_led: dict[str, Any] | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    _session: requests.Session = field(default_factory=requests.Session)

    def __post_init__(self) -> None:
        self.api_base = f"http://{self.robot_ip}:9090/v1"
        self.summary = {
            "robot_ip": self.robot_ip,
            "api_base": self.api_base,
            "ok": False,
            "errors": [],
            "preflight": {},
            "reachability": {},
            "stream": {},
            "tts": {},
            "led": {},
            "motion": {},
        }


def _url(state: ProbeState, path: str) -> str:
    return f"{state.api_base}/{path.lstrip('/')}"


def _request(
    state: ProbeState,
    method: str,
    path: str,
    *,
    timeout: float = HTTP_TIMEOUT_S,
    **kwargs: Any,
) -> requests.Response | None:
    try:
        return state._session.request(
            method,
            _url(state, path),
            timeout=timeout,
            **kwargs,
        )
    except requests.RequestException as exc:
        state.summary["errors"].append(f"{method} {path}: {exc}")
        return None


def _parse_json(resp: requests.Response | None) -> Any:
    if resp is None or not resp.content:
        return None
    try:
        return resp.json()
    except ValueError:
        return None


def check_reachability(state: ProbeState) -> bool:
    block: dict[str, Any] = {}
    ver_resp = _request(state, "GET", "devices/versions")
    if ver_resp is None or not ver_resp.ok:
        block["versions_ok"] = False
        if ver_resp is not None:
            block["versions_status"] = ver_resp.status_code
        state.summary["reachability"] = block
        return False
    block["versions_ok"] = True
    block["versions"] = _parse_json(ver_resp)

    bat_resp = _request(state, "GET", "devices/battery")
    if bat_resp is not None and bat_resp.ok:
        bat = _parse_json(bat_resp)
        block["battery"] = bat
        if isinstance(bat, dict):
            for key in ("percent", "level", "capacity", "value"):
                if key in bat and isinstance(bat[key], (int, float)):
                    block["battery_percent"] = float(bat[key])
                    break
        elif isinstance(bat, (int, float)):
            block["battery_percent"] = float(bat)

    vol_resp = _request(state, "GET", "devices/volume")
    if vol_resp is not None and vol_resp.ok:
        block["volume"] = _parse_json(vol_resp)

    state.summary["reachability"] = block
    return True


def _battery_percent(state: ProbeState) -> float | None:
    reach = state.summary.get("reachability") or {}
    pct = reach.get("battery_percent")
    if isinstance(pct, (int, float)):
        return float(pct)
    return None


def _mjpeg_urls(state: ProbeState) -> list[str]:
    base = f"http://{state.robot_ip}:8000"
    return [f"{base}/{p}" for p in MJPEG_PATH_CANDIDATES]


def probe_mjpeg_active(state: ProbeState) -> tuple[bool, str | None]:
    """Return whether an MJPEG endpoint responds and the working URL if any."""
    headers = {"User-Agent": "vigil-yanshee-probe"}
    for url in _mjpeg_urls(state):
        try:
            resp = state._session.get(
                url,
                stream=True,
                timeout=MJPEG_PROBE_TIMEOUT_S,
                headers=headers,
            )
            if resp.status_code != 200:
                resp.close()
                continue
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "multipart" in ctype or "jpeg" in ctype or "mjpeg" in ctype:
                # Read a small chunk to confirm body
                chunk = next(resp.iter_content(chunk_size=4096), b"")
                resp.close()
                if chunk:
                    return True, url
            resp.close()
        except requests.RequestException:
            continue
    return False, None


def read_tts_status(state: ProbeState, timestamp: int | None = None) -> str | None:
    params = {}
    if timestamp is not None:
        params["timestamp"] = timestamp
    resp = _request(state, "GET", "voice/tts", params=params or None)
    if resp is None or not resp.ok:
        return None
    data = _parse_json(resp)
    if isinstance(data, dict):
        for key in ("status", "state", "tts"):
            if key in data and isinstance(data[key], str):
                return data[key].lower()
        return str(data).lower()
    if isinstance(data, str):
        return data.lower()
    return resp.text.strip().lower() or None


def preflight(state: ProbeState) -> None:
    stream_active, stream_url = probe_mjpeg_active(state)
    tts_status = read_tts_status(state)
    busy = tts_status is not None and tts_status not in ("idle", "")
    pf: dict[str, Any] = {
        "stream_already_active": stream_active,
        "stream_url_detected": stream_url,
        "tts_status": tts_status,
        "tts_busy": busy,
    }
    state.summary["preflight"] = pf


def open_video_stream(state: ProbeState, resolution: str) -> bool:
    stream_active, _ = probe_mjpeg_active(state)
    if stream_active:
        state.stream_opened_by_probe = False
        state.summary["stream"]["using_existing_stream"] = True
        return True

    resp = _request(
        state,
        "POST",
        "visions/streams",
        json={"resolution": resolution},
    )
    if resp is None:
        return False
    if resp.ok:
        state.stream_opened_by_probe = True
        state.summary["stream"]["opened_resolution"] = resolution
        time.sleep(1.0)
        return True

    # May already be open on robot without us seeing MJPEG yet
    if resp.status_code in (400, 409, 423):
        active, url = probe_mjpeg_active(state)
        if active:
            state.stream_opened_by_probe = False
            state.summary["stream"]["using_existing_stream"] = True
            state.summary["stream"]["open_post_note"] = resp.status_code
            state.summary["stream"]["stream_url_detected"] = url
            return True
    state.summary["errors"].append(
        f"POST visions/streams failed: {resp.status_code} {resp.text[:200]}"
    )
    return False


def close_video_stream(state: ProbeState) -> None:
    if not state.stream_opened_by_probe:
        return
    _request(state, "DELETE", "visions/streams")
    state.stream_opened_by_probe = False


def resolve_stream_url(state: ProbeState) -> str | None:
    detected = (state.summary.get("preflight") or {}).get("stream_url_detected")
    if isinstance(detected, str):
        active, url = probe_mjpeg_active(state)
        if active and url:
            return url
    active, url = probe_mjpeg_active(state)
    if url:
        state.summary["stream"]["verified_url"] = url
        return url
    return None


def _frame_digest(frame: np.ndarray) -> str:
    return hashlib.md5(frame.tobytes(), usedforsecurity=False).hexdigest()


def measure_stream(
    state: ProbeState,
    stream_url: str,
    duration_s: float = STREAM_READ_SECONDS,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {"url": stream_url, "duration_s": duration_s}
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        metrics["opened"] = False
        state.summary["errors"].append(f"VideoCapture failed: {stream_url}")
        return metrics

    metrics["opened"] = True
    t0 = time.perf_counter()
    deadline = t0 + duration_s
    first_frame_s: float | None = None
    frames = 0
    duplicates = 0
    last_digest: str | None = None
    width = height = 0

    while time.perf_counter() < deadline:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        now = time.perf_counter()
        if first_frame_s is None:
            first_frame_s = now - t0
        h, w = frame.shape[:2]
        width, height = w, h
        dig = _frame_digest(frame)
        if dig == last_digest:
            duplicates += 1
        last_digest = dig
        frames += 1

    elapsed = max(time.perf_counter() - t0, 1e-6)
    cap.release()

    metrics["frame_width"] = width
    metrics["frame_height"] = height
    metrics["frames_read"] = frames
    metrics["read_fps"] = round(frames / elapsed, 3)
    metrics["duplicate_frame_rate"] = round(duplicates / max(frames, 1), 4)
    metrics["time_to_first_frame_s"] = (
        round(first_frame_s, 4) if first_frame_s is not None else None
    )
    return metrics


def try_alt_resolution(state: ProbeState) -> dict[str, Any]:
    out: dict[str, Any] = {"resolution": ALT_RESOLUTION}
    if not state.stream_opened_by_probe:
        out["skipped"] = "not_owner_of_stream"
        return out
    close_video_stream(state)
    time.sleep(0.5)
    resp = _request(
        state,
        "POST",
        "visions/streams",
        json={"resolution": ALT_RESOLUTION},
    )
    if resp is not None and resp.ok:
        state.stream_opened_by_probe = True
        out["accepted"] = True
        time.sleep(0.8)
        url = resolve_stream_url(state)
        if url:
            snap = measure_stream(state, url, duration_s=2.0)
            out["sample"] = {
                "frame_width": snap.get("frame_width"),
                "frame_height": snap.get("frame_height"),
                "read_fps": snap.get("read_fps"),
            }
    else:
        out["accepted"] = False
        if resp is not None:
            out["status_code"] = resp.status_code
        # Re-open default so cleanup still works
        open_video_stream(state, DEFAULT_RESOLUTION)
    return out


def get_button_led(state: ProbeState) -> dict[str, Any] | None:
    resp = _request(state, "GET", "devices/led")
    if resp is None or not resp.ok:
        return None
    data = _parse_json(resp)
    if isinstance(data, dict):
        return data
    return None


def set_button_led(
    state: ProbeState,
    *,
    color: str,
    mode: str,
) -> bool:
    resp = _request(
        state,
        "PUT",
        "devices/led",
        json={"type": "button", "color": color, "mode": mode},
    )
    return resp is not None and resp.ok


def restore_button_led(state: ProbeState) -> None:
    initial = state.initial_button_led
    if isinstance(initial, dict) and {"color", "mode"}.issubset(initial.keys()):
        set_button_led(
            state,
            color=str(initial.get("color", "white")),
            mode=str(initial.get("mode", "on")),
        )
    else:
        set_button_led(state, color="white", mode="on")


def run_tts_test(state: ProbeState) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pf = state.summary.get("preflight") or {}
    if pf.get("tts_busy") and not state.force:
        out["skipped"] = "tts_busy"
        return out

    ts = int(time.time())
    payload: dict[str, Any] = {
        "tts": TTS_PHRASE,
        "interrupt": bool(state.force),
        "timestamp": ts,
    }
    resp = _request(state, "PUT", "voice/tts", json=payload)
    if resp is None or not resp.ok:
        out["started"] = False
        if resp is not None:
            out["status_code"] = resp.status_code
        return out

    out["started"] = True
    out["timestamp"] = ts
    t0 = time.perf_counter()
    deadline = t0 + TTS_IDLE_TIMEOUT_S
    final_status = None
    while time.perf_counter() < deadline:
        st = read_tts_status(state, ts)
        final_status = st
        if st in ("idle",):
            break
        time.sleep(TTS_POLL_INTERVAL_S)
    out["final_status"] = final_status
    out["time_to_idle_s"] = round(time.perf_counter() - t0, 3)
    return out


def run_led_test(state: ProbeState) -> dict[str, Any]:
    out: dict[str, Any] = {}
    state.initial_button_led = get_button_led(state)
    out["initial_captured"] = state.initial_button_led is not None
    seq = (
        ("green", "on"),
        ("red", "on"),
    )
    results = []
    for color, mode in seq:
        results.append({"color": color, "mode": mode, "ok": set_button_led(state, color=color, mode=mode)})
        time.sleep(0.4)
    out["steps"] = results
    restore_button_led(state)
    out["restored"] = True
    return out


def run_motion_test(state: ProbeState) -> dict[str, Any]:
    out: dict[str, Any] = {"enabled": True}
    if not state.allow_motion:
        out["skipped"] = "allow_motion_not_set"
        return out

    pct = _battery_percent(state)
    out["battery_percent"] = pct
    if pct is not None and pct < MOTION_MIN_BATTERY_PCT:
        out["skipped"] = "battery_below_threshold"
        return out

    moves = []
    for angle in NECK_MOTION_SEQUENCE:
        angle = max(NECK_MIN, min(NECK_MAX, int(angle)))
        resp = _request(
            state,
            "PUT",
            "servos/angles",
            json={
                "angles": {"NeckLR": angle},
                "runtime": NECK_RUNTIME_MS,
            },
        )
        ok = resp is not None and resp.ok
        moves.append({"NeckLR": angle, "ok": ok, "runtime_ms": NECK_RUNTIME_MS})
        if not ok and resp is not None:
            moves[-1]["status_code"] = resp.status_code
        time.sleep((NECK_RUNTIME_MS / 1000.0) + 0.15)

    out["moves"] = moves
    return out


def cleanup(state: ProbeState) -> None:
    try:
        restore_button_led(state)
    except Exception:  # noqa: BLE001
        pass
    close_video_stream(state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe a Yanshee robot API (stream, TTS, LED; optional neck motion).",
    )
    parser.add_argument(
        "--robot-ip",
        required=True,
        help="Robot IPv4 address (required; never hardcode).",
    )
    parser.add_argument(
        "--allow-motion",
        action="store_true",
        default=False,
        help="Run slow NeckLR motion sequence (default OFF).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Interrupt busy TTS when starting probe speech.",
    )
    args = parser.parse_args(argv)

    ip = args.robot_ip.strip()
    print(f"robot_ip={ip}", flush=True)

    state = ProbeState(robot_ip=ip, force=args.force, allow_motion=args.allow_motion)

    def _on_signal(signum: int, _frame: Any) -> None:
        cleanup(state)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    try:
        if not check_reachability(state):
            cleanup(state)
            print(json.dumps(state.summary, indent=2))
            return 1

        preflight(state)

        if not open_video_stream(state, DEFAULT_RESOLUTION):
            cleanup(state)
            print(json.dumps(state.summary, indent=2))
            return 1

        stream_url = resolve_stream_url(state)
        if not stream_url:
            state.summary["errors"].append("Could not verify MJPEG stream URL on port 8000")
            cleanup(state)
            print(json.dumps(state.summary, indent=2))
            return 1

        state.summary["stream"]["primary_metrics"] = measure_stream(state, stream_url)
        state.summary["stream"]["alt_resolution"] = try_alt_resolution(state)

        state.summary["tts"] = run_tts_test(state)
        state.summary["led"] = run_led_test(state)
        state.summary["motion"] = run_motion_test(state)

        state.summary["ok"] = not state.summary["errors"]
    finally:
        cleanup(state)

    print(json.dumps(state.summary, indent=2))
    return 0 if state.summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
