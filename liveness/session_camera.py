"""Open research-session camera (webcam index or Yanshee robot MJPEG)."""

from __future__ import annotations

from argparse import Namespace
from typing import Any


def camera_mode(camera: Any) -> str | int:
    if isinstance(camera, str) and camera.startswith("file:"):
        if not camera[5:]:
            raise ValueError("file: requires a video path or JPEG directory")
        return camera
    if isinstance(camera, str) and camera.strip().lower() == "robot":
        return "robot"
    if camera == "robot":
        return "robot"
    try:
        return int(camera)
    except (TypeError, ValueError):
        return int(str(camera).strip())


def is_robot_camera(camera: Any) -> bool:
    return camera_mode(camera) == "robot"


def require_robot_ip(args: Namespace, *, context: str) -> str:
    ip = str(getattr(args, "robot_ip", "") or "").strip()
    if not ip:
        raise SystemExit(f"{context} requires --robot-ip (IPv4 of your Yanshee robot).")
    return ip


def open_session_camera(args: Namespace) -> Any:
    """Return an OpenCV-compatible capture (webcam or ``YansheeRobotCapture``)."""
    mode = camera_mode(getattr(args, "camera", 0))
    if isinstance(mode, str) and mode.startswith("file:"):
        from injection_source import FileCapture

        return FileCapture(mode[5:], loop=bool(getattr(args, "file_loop", False)),
                           stop_event=getattr(args, "_session_stop", None))
    if mode == "robot":
        from yanshee_robot_camera import open_yanshee_robot_camera

        ip = require_robot_ip(args, context="--camera robot")
        force = bool(getattr(args, "robot_force", False))
        resolution = str(getattr(args, "robot_resolution", "640x480"))
        stop_event = getattr(args, "_session_stop", None)
        cap, _url = open_yanshee_robot_camera(
            ip,
            resolution=resolution,
            force=force,
            stop_event=stop_event,
        )
        return cap

    from live_friend_auth import _open_camera

    return _open_camera(int(mode))
