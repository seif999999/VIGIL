"""Stream a fake webcam preview to the Webots robot display (no webcam needed).

Same wire format as liveness/webots_preview_sender.py (b"VGPV" + len + JPEG).
Needs numpy + opencv-python (already used elsewhere in this project).

  python fake_preview_sender.py                 # 5 fps until Ctrl+C
  python fake_preview_sender.py --seconds 20
  python fake_preview_sender.py --bad-every 7   # inject garbage/bad JPEGs
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "controllers" / "vigil_robot_listener"))

from preview_protocol import pack_frame  # noqa: E402

DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 5021
SIZE = (160, 120)


def make_frames():
    """Endless 160x120 BGR frames: the poster face, panning, with a frame counter."""
    import cv2
    import numpy as np

    src = cv2.imread(str(HERE / "textures" / "face_target.jpg"))
    if src is None:  # fall back to a gradient
        src = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
        src = cv2.merge([src, src[::-1], src])
    big = cv2.resize(src, (SIZE[0] * 2, SIZE[1] * 2), interpolation=cv2.INTER_AREA)
    n = 0
    while True:
        dx = int(80 + 70 * np.sin(n / 8.0))  # 10..150, window stays inside 320x240
        crop = big[60:60 + SIZE[1], dx:dx + SIZE[0]].copy()
        cv2.putText(crop, f"#{n}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        yield crop
        n += 1


def encode(frame) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes()


def run(host: str, port: int, fps: float, seconds: float | None, bad_every: int,
        send=None, sleep=time.sleep, frames=None) -> int:
    sock = None
    if send is None:
        try:
            sock = socket.create_connection((host, port), timeout=3.0)
        except OSError as exc:
            print(f"cannot connect to {host}:{port}: {exc}\n"
                  "Start Webots (world loaded, Play pressed) first.", file=sys.stderr)
            return 2
        send = sock.sendall
    frames = frames or make_frames()
    t_end = None if seconds is None else time.monotonic() + seconds
    i = 0
    try:
        while t_end is None or time.monotonic() < t_end:
            jpeg = encode(next(frames))
            i += 1
            if bad_every and i % bad_every == 0:
                send(pack_frame(jpeg[: len(jpeg) // 2]))  # truncated JPEG
                send(b"\x00garbage\xff\xd8")  # unframed junk
            else:
                send(pack_frame(jpeg))
            sleep(1.0 / fps)
    except (KeyboardInterrupt, OSError):
        pass
    finally:
        if sock is not None:
            sock.close()
    print(f"sent {i} frames")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    p.add_argument("--bad-every", type=int, default=0, help="inject bad data every Nth frame")
    a = p.parse_args(argv)
    return run(a.host, a.port, a.fps, a.seconds, a.bad_every)


if __name__ == "__main__":
    raise SystemExit(main())
