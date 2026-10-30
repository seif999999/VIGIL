"""Webots controller: VIGIL decision events (TCP :5020) -> robot colour + display.

The VIGIL research runner (liveness/live_research_e2e_auth.py
--webots-host/--webots-port) is the TCP *client*; this controller is the
*server*. It never streams camera frames and ignores the Webots camera.

Everything socket-related is non-blocking and runs inside the normal
``robot.step`` loop, so it can never stall the simulation. Parsing and the
state machine live in ``event_parser.py`` (pure, unit-tested).

Env (all optional):
  VIGIL_WEBOTS_LISTEN_HOST  default 127.0.0.1
  VIGIL_WEBOTS_LISTEN_PORT  default 5020
  VIGIL_WEBOTS_SNAPSHOT_DIR if set, save a 3D-view PNG after each state change
                            (verification aid only)
"""

from __future__ import annotations

import os
import socket
import time
from pathlib import Path

from controller import Supervisor

from event_parser import LineBuffer, RobotState, idle_state, parse_line, reduce, tick

HOST = os.environ.get("VIGIL_WEBOTS_LISTEN_HOST", "127.0.0.1")
PORT = int(os.environ.get("VIGIL_WEBOTS_LISTEN_PORT", "5020"))
SNAPSHOT_DIR = os.environ.get("VIGIL_WEBOTS_SNAPSHOT_DIR")

BIND_RETRY_S = 2.0
MAX_RECV_PER_STEP = 64 * 1024
MALFORMED_LOG_LIMIT = 20  # then stay quiet (counter keeps counting)
FONT = "Lucida Console"  # monospaced -> predictable centering
# Display sizes are in pixels: 0.6 em/char * 4/3 (pt->px) ~ 0.8; measured ~0.82
# on R2025a/Windows. Too small clips/overlaps text; too large just shrinks it.
CHAR_W = 0.82


def log(msg: str) -> None:
    print(f"[vigil_robot_listener] {msg}", flush=True)


def _rgb_int(rgb) -> int:
    r, g, b = (max(0, min(255, int(round(c * 255)))) for c in rgb)
    return (r << 16) | (g << 8) | b


def _mix(a, b, t: float):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))


# ------------------------------------------------------------------ network --
class Listener:
    """Non-blocking TCP server: one active client, newest connection wins."""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._srv: socket.socket | None = None
        self._cli: socket.socket | None = None
        self._buf = LineBuffer()
        self._next_bind = 0.0
        self._bind_error_logged = False
        self.bind_error: str | None = None
        self.malformed = 0

    @property
    def listening(self) -> bool:
        return self._srv is not None

    def _try_bind(self) -> None:
        now = time.monotonic()
        if now < self._next_bind:
            return
        self._next_bind = now + BIND_RETRY_S
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((self.host, self.port))  # no SO_REUSEADDR: detect a busy port
            s.listen(1)
            s.setblocking(False)
        except OSError as exc:
            s.close()
            self.bind_error = str(exc)
            if not self._bind_error_logged:
                log(f"cannot listen on {self.host}:{self.port}: {exc} (retrying)")
                self._bind_error_logged = True
            return
        self._srv = s
        self.bind_error = None
        self._bind_error_logged = False
        log(f"listening on {self.host}:{self.port}")

    def _drop_client(self, why: str) -> None:
        if self._cli is not None:
            try:
                self._cli.close()
            except OSError:
                pass
            self._cli = None
            log(f"client disconnected ({why})")

    def poll(self) -> list[dict]:
        """Accept/recv without blocking. Returns newly parsed event dicts."""
        if self._srv is None:
            self._try_bind()
            return []
        try:  # newest connection replaces the old one (sender reconnects)
            conn, addr = self._srv.accept()
            conn.setblocking(False)
            self._drop_client("replaced by new connection") if self._cli else None
            self._cli = conn
            self._buf.reset()
            log(f"client connected from {addr[0]}:{addr[1]}")
        except (BlockingIOError, InterruptedError):
            pass
        except OSError as exc:
            log(f"accept error: {exc}")
        events: list[dict] = []
        if self._cli is None:
            return events
        try:
            data = self._cli.recv(MAX_RECV_PER_STEP)
        except (BlockingIOError, InterruptedError):
            return events
        except OSError as exc:  # reset / aborted
            self._drop_client(str(exc))
            return events
        if not data:
            self._drop_client("closed by peer")
            return events
        for line in self._buf.feed(data):
            res = parse_line(line)
            if res.ok:
                events.append(res.event)
            else:
                self.malformed += 1
                if self.malformed <= MALFORMED_LOG_LIMIT:
                    log(f"ignored line: {res.error}")
        return events

    def close(self) -> None:
        self._drop_client("shutdown")
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None


# ------------------------------------------------------------------- visuals --
def find_body_fields(robot):
    """(baseColor, emissiveColor) fields of the robot's body Shape, or (None, None)."""
    try:
        children = robot.getSelf().getField("children")
        for i in range(children.getCount()):
            node = children.getMFNode(i)
            if node is not None and node.getTypeName() == "Shape":
                app = node.getField("appearance").getSFNode()
                if app is not None:
                    return app.getField("baseColor"), app.getField("emissiveColor")
    except Exception as exc:  # noqa: BLE001
        log(f"body recolour unavailable: {exc}")
    return None, None


EMISSIVE_SHARE = 0.15  # small glow so the state colour reads from afar; more washes it out


def set_body(base_f, emis_f, rgb) -> None:
    if base_f is not None:
        base_f.setSFColor(list(rgb))
    if emis_f is not None:
        emis_f.setSFColor([c * EMISSIVE_SHARE for c in rgb])


def render_display(display, state: RobotState, footer: str = "") -> None:
    w, h = display.getWidth(), display.getHeight()
    display.setAlpha(1.0)
    display.setColor(_rgb_int(state.bg_rgb))
    display.fillRectangle(0, 0, w, h)

    longest = max(sum(len(s.text) for s in line) for line in state.lines)
    size = max(12, min(34, int((w - 16) / (CHAR_W * max(longest, 1)))))
    line_h = int(size * 1.35)
    y = (h - line_h * len(state.lines)) // 2
    display.setFont(FONT, size, True)
    for line in state.lines:
        total = int(sum(len(s.text) for s in line) * CHAR_W * size)
        x = max(4, (w - total) // 2)
        for seg in line:
            color = state.fg_rgb
            if seg.style == "dim":
                color = _mix(state.fg_rgb, state.bg_rgb, 0.55)
            display.setColor(_rgb_int(color))
            display.drawText(seg.text, x, y)
            x += int(len(seg.text) * CHAR_W * size)
        y += line_h
    if footer:
        display.setFont(FONT, 12, True)
        display.setColor(_rgb_int(_mix(state.fg_rgb, state.bg_rgb, 0.4)))
        display.drawText(footer, 6, h - 18)


def describe(state: RobotState) -> str:
    text = " / ".join("".join(s.text for s in line) for line in state.lines)
    return f"state={state.kind} body={tuple(round(c, 2) for c in state.body_rgb)} text={text!r}"


def world_diag(robot) -> str:
    """One-line scene summary (snapshot/debug mode only)."""
    parts = []
    try:
        ch = robot.getRoot().getField("children")
        for i in range(ch.getCount()):
            n = ch.getMFNode(i)
            t = n.getTypeName()
            if t == "WorldInfo":
                parts.append(
                    f"coordinateSystem={n.getField('coordinateSystem').getSFString()} "
                    f"gravity={n.getField('gravity').getSFVec3f()}"
                )
            elif t == "Viewpoint":
                parts.append(
                    f"Viewpoint pos={n.getField('position').getSFVec3f()} "
                    f"orient={n.getField('orientation').getSFRotation()}"
                )
        parts.append(f"robot_pos={robot.getSelf().getPosition()}")
    except Exception as exc:  # noqa: BLE001
        parts.append(f"diag failed: {exc}")
    return " | ".join(parts)


# ---------------------------------------------------------------------- main --
def main() -> None:
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    display = robot.getDevice("display")
    base_f, emis_f = find_body_fields(robot)
    # Camera intentionally never enabled: this controller ignores video.

    listener = Listener(HOST, PORT)
    state = idle_state(robot.getTime())
    shown: tuple | None = None
    snap_countdown = -1
    snap_n = 0
    if SNAPSHOT_DIR:
        Path(SNAPSHOT_DIR).mkdir(parents=True, exist_ok=True)

    def footer_text() -> str:
        if state.kind != "idle":
            return ""
        if listener.bind_error:
            return f"PORT {PORT} BUSY"
        return f"listening :{PORT}" if listener.listening else "starting..."

    try:
        steps = 0
        while robot.step(timestep) != -1:
            steps += 1
            if SNAPSHOT_DIR and steps in (3, 300):
                with open(Path(SNAPSHOT_DIR) / "world_diag.log", "a") as fh:
                    fh.write(f"step {steps}: {world_diag(robot)}\n")
            now = robot.getTime()
            for ev in listener.poll():
                state = reduce(state, ev, now)
            state = tick(state, now)

            key = (state.kind, state.lines, state.body_rgb, footer_text())
            if key != shown:
                shown = key
                set_body(base_f, emis_f, state.body_rgb)
                render_display(display, state, footer_text())
                if state.kind != "idle" or snap_n == 0:
                    log(describe(state))
                if SNAPSHOT_DIR:
                    snap_countdown = 4  # let the new frame render first
                    if base_f is not None:  # read the colour back from the scene
                        with open(Path(SNAPSHOT_DIR) / "body_color.log", "a") as fh:
                            fh.write(
                                f"{state.kind} baseColor="
                                f"{[round(c, 2) for c in base_f.getSFColor()]}\n"
                            )
            if snap_countdown >= 0:
                if snap_countdown == 0:
                    snap_n += 1
                    robot.exportImage(
                        str(Path(SNAPSHOT_DIR) / f"snap_{snap_n:02d}_{state.kind}.png"), 90
                    )
                snap_countdown -= 1
    finally:
        listener.close()


if __name__ == "__main__":
    main()
