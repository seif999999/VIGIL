"""Webots controller: VIGIL decision events (TCP :5020) -> robot colour + display.

The VIGIL research runner (liveness/live_research_e2e_auth.py
--webots-host/--webots-port) is the TCP *client*; this controller is the
*server*. It ignores the Webots camera.

Optional webcam preview: a second listener (default :5021, runner flag
--webots-preview) receives small JPEG frames and shows the latest one above
the status text. No preview connected (or a stale one) -> the display looks
exactly as without it.

Everything socket-related is non-blocking and runs inside the normal
``robot.step`` loop, so it can never stall the simulation. Parsing, framing
and the state machine live in pure modules (event_parser.py,
preview_protocol.py, tcp_server.py), unit-tested without Webots.

Env (all optional):
  VIGIL_WEBOTS_LISTEN_HOST   default 127.0.0.1
  VIGIL_WEBOTS_LISTEN_PORT   default 5020
  VIGIL_WEBOTS_PREVIEW_PORT  default 5021
  VIGIL_WEBOTS_SNAPSHOT_DIR  if set, save a 3D-view PNG after each state change
                             (verification aid only)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from controller import Supervisor

from event_parser import LineBuffer, RobotState, idle_state, parse_line, reduce, tick
from preview_protocol import FrameBuffer, valid_preview_jpeg
from tcp_server import NonBlockingServer

HOST = os.environ.get("VIGIL_WEBOTS_LISTEN_HOST", "127.0.0.1")
PORT = int(os.environ.get("VIGIL_WEBOTS_LISTEN_PORT", "5020"))
PREVIEW_PORT = int(os.environ.get("VIGIL_WEBOTS_PREVIEW_PORT", "5021"))
SNAPSHOT_DIR = os.environ.get("VIGIL_WEBOTS_SNAPSHOT_DIR")

MALFORMED_LOG_LIMIT = 20  # then stay quiet (counter keeps counting)
PREVIEW_STALE_S = 1.5  # no new frame for this long -> hide the preview
PREVIEW_LOG_LIMIT = 10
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
    """Event port: newline-delimited JSON -> parsed event dicts."""

    def __init__(self, host: str, port: int) -> None:
        self._buf = LineBuffer()
        self._srv = NonBlockingServer(
            host, port, name="events", log=log, on_connect=self._buf.reset
        )
        self.malformed = 0

    @property
    def listening(self) -> bool:
        return self._srv.listening

    @property
    def bind_error(self):
        return self._srv.bind_error

    def poll(self) -> list[dict]:
        events: list[dict] = []
        for chunk in self._srv.poll():
            for line in self._buf.feed(chunk):
                res = parse_line(line)
                if res.ok:
                    events.append(res.event)
                else:
                    self.malformed += 1
                    if self.malformed <= MALFORMED_LOG_LIMIT:
                        log(f"ignored line: {res.error}")
        return events

    def close(self) -> None:
        self._srv.close()


class PreviewListener:
    """Preview port: framed JPEGs -> latest valid frame (bytes) + arrival time."""

    def __init__(self, host: str, port: int) -> None:
        self._buf = FrameBuffer()
        self._srv = NonBlockingServer(
            host, port, name="preview", log=log, on_connect=self._buf.reset
        )
        self.latest: bytes | None = None
        self.seq = 0  # increments for every accepted frame
        self.last_t = 0.0
        self.rejected = 0

    def poll(self, now: float) -> bool:
        """True if a new valid frame arrived this step."""
        got = False
        for chunk in self._srv.poll():
            for payload in self._buf.feed(chunk):
                if valid_preview_jpeg(payload) is None:
                    self.rejected += 1
                    if self.rejected <= PREVIEW_LOG_LIMIT:
                        log("preview: ignored a bad/oversized/truncated JPEG")
                    continue
                self.latest, self.last_t = payload, now
                self.seq += 1
                got = True
        return got

    def active(self, now: float) -> bool:
        return (
            self.latest is not None
            and self._srv.client_connected
            and (now - self.last_t) <= PREVIEW_STALE_S
        )

    def close(self) -> None:
        self._srv.close()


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


PREVIEW_W, PREVIEW_H, PREVIEW_Y = 160, 120, 4  # preview sits at the top, centred


def load_preview_image(display, jpeg: bytes):
    """Display image ref for a JPEG (Webots loads from a file), or None."""
    path = os.path.join(tempfile.gettempdir(), "vigil_robot_preview.jpg")
    try:
        with open(path, "wb") as fh:
            fh.write(jpeg)
        ref = display.imageLoad(path)
        return ref if ref else None
    except Exception:  # noqa: BLE001
        return None


def render_display(display, state: RobotState, footer: str = "", preview_ref=None) -> None:
    w, h = display.getWidth(), display.getHeight()
    display.setAlpha(1.0)
    display.setColor(_rgb_int(state.bg_rgb))
    display.fillRectangle(0, 0, w, h)

    # Text area: whole screen, or the part below the preview when one is shown.
    top = 0
    if preview_ref is not None:
        px = (w - PREVIEW_W) // 2
        display.imagePaste(preview_ref, px, PREVIEW_Y, False)
        display.setColor(_rgb_int(state.fg_rgb))
        display.drawRectangle(px - 1, PREVIEW_Y - 1, PREVIEW_W + 1, PREVIEW_H + 1)
        top = PREVIEW_Y + PREVIEW_H + 6
        footer = ""
    area_h = h - top

    longest = max(sum(len(s.text) for s in line) for line in state.lines)
    size = max(12, min(34, int((w - 16) / (CHAR_W * max(longest, 1)))))
    if preview_ref is not None:  # keep every line inside the lower area
        size = max(12, min(size, int(area_h / (1.35 * len(state.lines)))))
    line_h = int(size * 1.35)
    y = top + (area_h - line_h * len(state.lines)) // 2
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
    preview = PreviewListener(HOST, PREVIEW_PORT)
    state = idle_state(robot.getTime())
    shown: tuple | None = None
    prev_key: tuple | None = None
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
            preview.poll(now)
            preview_on = preview.active(now)

            key = (
                state.kind, state.lines, state.body_rgb, footer_text(),
                preview.seq if preview_on else None,
            )
            if key != shown:
                prev_key, shown = shown, key
                set_body(base_f, emis_f, state.body_rgb)
                ref = load_preview_image(display, preview.latest) if preview_on else None
                render_display(display, state, footer_text(), ref)
                if ref is not None:
                    display.imageDelete(ref)
                if prev_key is None or key[:4] != prev_key[:4]:
                    log(describe(state))  # state changes only, not every preview frame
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
        preview.close()


if __name__ == "__main__":
    main()
