"""Yanshee robot camera + voice tests (fake HTTP/MJPEG only)."""

from __future__ import annotations

import json
import queue
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from attempt_telemetry import AttemptTelemetry
from challenge1_tts import (
    clear_robot_speech_backend,
    set_robot_speech_backend,
    speak_instruction,
    speak_laptop_only,
)
from robot_tts import RobotTtsWorker
from robot_voice import (
    PHRASE_CANNOT_SEE,
    PHRASE_EMPTY_GALLERY,
    RobotVoiceController,
    deny_phrase,
    enroll_success_phrase,
    speech_display_name,
)
from session_camera import open_session_camera
from yanshee_http import YansheeHttpClient, detect_tts_format, parse_battery_percent_json
from yanshee_neck_center import battery_percent
from yanshee_neck_center import DEFAULT_NECK_CENTER, center_neck, read_neck_lr
from yanshee_robot_camera import YansheeRobotCapture


class _FakeTtsState:
    def __init__(self) -> None:
        self.puts: list[dict[str, Any]] = []
        self._busy_until: dict[int, float] = {}
        self._lock = threading.Lock()

    def put(self, payload: dict[str, Any]) -> None:
        ts = int(payload["timestamp"])
        with self._lock:
            self.puts.append(dict(payload))
            self._busy_until[ts] = time.time() + 0.35

    def status(self, ts: int) -> dict[str, Any]:
        with self._lock:
            until = self._busy_until.get(ts)
            if until is not None and time.time() < until:
                return {"status": "run", "timestamp": ts}
            return {"status": "idle", "timestamp": ts}


class _FakeRobotState:
    stream_open = False
    tts = _FakeTtsState()
    volume = 55
    battery_ok = True
    battery_percent = 99
    neck_lr = 95
    motion_state = "idle"
    servo_read_ok = True

    def __init__(self) -> None:
        self.stream_open = False
        self.tts = _FakeTtsState()
        self.volume = 55
        self.battery_ok = True
        self.battery_percent = 99
        self.neck_lr = 95
        self.motion_state = "idle"
        self.servo_read_ok = True
        self.servo_puts: list[dict[str, Any]] = []


class FakeYansheeHandler(BaseHTTPRequestHandler):
    server_version = "FakeYanshee/1.0"

    def log_message(self, *_args: Any) -> None:
        return

    def _read_json(self) -> Any:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return None
        return json.loads(self.rfile.read(n))

    def do_GET(self) -> None:  # noqa: N802
        state: _FakeRobotState = self.server.state  # type: ignore[attr-defined]
        if self.path.startswith("/v1/devices/versions"):
            self._json(400, {"code": 1, "msg": "GET not supported on this robot"})
            return
        if self.path.startswith("/v1/devices/battery"):
            if state.battery_ok:
                self._json(
                    200,
                    {"code": 0, "percent": int(state.battery_percent)},
                )
            else:
                self.send_error(404)
            return
        if self.path.startswith("/v1/servos/angles"):
            if not state.servo_read_ok:
                self.send_error(404)
                return
            self._json(200, {"data": {"NeckLR": int(state.neck_lr)}})
            return
        if self.path.startswith("/v1/servos/mode"):
            self._json(200, {"status": state.motion_state})
            return
        if self.path.startswith("/v1/devices/volume"):
            self._json(200, {"volume": state.volume})
            return
        if self.path.startswith("/v1/visions/streams"):
            self.send_error(405)
            return
        if self.path.startswith("/v1/voice/tts"):
            q = self.path.split("timestamp=", 1)
            ts = int(q[1]) if len(q) == 2 else 0
            self._json(200, state.tts.status(ts))
            return
        self.send_error(404)

    def do_PUT(self) -> None:  # noqa: N802
        state: _FakeRobotState = self.server.state  # type: ignore[attr-defined]
        body = self._read_json()
        if self.path.startswith("/v1/servos/angles") and isinstance(body, dict):
            angles = body.get("angles") or {}
            state.servo_puts.append(dict(body))
            if "NeckLR" in angles:
                state.neck_lr = int(angles["NeckLR"])
            self._json(
                200,
                {"code": 0, "data": {"NeckLR": True}, "msg": "success"},
            )
            return
        if self.path.startswith("/v1/servos/mode") and isinstance(body, dict):
            if str(body.get("mode", "")).lower() == "program":
                self.send_error(403)
                return
            state.motion_state = str(body.get("mode", "idle"))
            self._json(200, {"ok": True})
            return
        if self.path.startswith("/v1/voice/tts") and isinstance(body, dict):
            state.tts.put(body)
            self._json(200, {"ok": True})
            return
        if self.path.startswith("/v1/devices/volume") and isinstance(body, dict):
            state.volume = int(body.get("volume", state.volume))
            self._json(200, {"ok": True})
            return
        if self.path.startswith("/v1/visions/streams"):
            self.send_error(405)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        state: _FakeRobotState = self.server.state  # type: ignore[attr-defined]
        if self.path.startswith("/v1/visions/streams"):
            if state.stream_open:
                self.send_error(409)
                return
            state.stream_open = True
            self._json(200, {"ok": True})
            return
        self.send_error(404)

    def do_DELETE(self) -> None:  # noqa: N802
        state: _FakeRobotState = self.server.state  # type: ignore[attr-defined]
        if self.path.startswith("/v1/visions/streams"):
            state.stream_open = False
            self._json(200, {"ok": True})
            return
        if self.path.startswith("/v1/voice/tts"):
            self._json(200, {"ok": True})
            return
        self.send_error(404)

    def _json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class FakeMjpegHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        api_state: _FakeRobotState | None = getattr(
            self.server, "api_state", None
        )  # type: ignore[attr-defined]
        if api_state is not None and not api_state.stream_open:
            self.send_error(404)
            return
        if not self.path.endswith("stream.mjpg"):
            self.send_error(404)
            return
        boundary = b"frame"
        img = np.random.default_rng(1).integers(40, 200, (120, 160, 3), dtype=np.uint8)
        _ok, jpeg = cv2.imencode(".jpg", img)
        jpeg_bytes = jpeg.tobytes()
        frame = (
            b"--" + boundary + b"\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpeg_bytes
            + b"\r\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary.decode()}")
        self.send_header("Content-Length", str(len(frame) * 3))
        self.end_headers()
        for _ in range(3):
            self.wfile.write(frame)
            self.wfile.flush()
            time.sleep(0.02)


class FakeYansheeServers:
    def __init__(self) -> None:
        self.state = _FakeRobotState()
        self.api = ThreadingHTTPServer(("127.0.0.1", 0), FakeYansheeHandler)
        self.api.state = self.state  # type: ignore[attr-defined]
        self.mjpeg = ThreadingHTTPServer(("127.0.0.1", 0), FakeMjpegHandler)
        self.mjpeg.api_state = self.state  # type: ignore[attr-defined]
        self._threads: list[threading.Thread] = []

    @property
    def api_port(self) -> int:
        return int(self.api.server_address[1])

    @property
    def mjpeg_port(self) -> int:
        return int(self.mjpeg.server_address[1])

    def __enter__(self) -> FakeYansheeServers:
        for srv in (self.api, self.mjpeg):
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.api.shutdown()
        self.mjpeg.shutdown()


def _patch_robot_hosts(srv: FakeYansheeServers):
    api_port = srv.api_port
    mjpeg_port = srv.mjpeg_port

    def fake_base(ip: str) -> str:
        return f"http://127.0.0.1:{api_port}/v1"

    def fake_mjpeg_urls(_self: YansheeHttpClient) -> list[str]:
        return [f"http://127.0.0.1:{mjpeg_port}/stream.mjpg"]

    return (
        patch("yanshee_http.api_base", side_effect=fake_base),
        patch.object(YansheeHttpClient, "mjpeg_urls", fake_mjpeg_urls),
    )


class RobotTtsSequencingTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_robot_speech_backend()

    def tearDown(self) -> None:
        clear_robot_speech_backend()

    def test_timestamps_strictly_increasing_and_wait_idle(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            laptop: queue.Queue[str] = queue.Queue()
            with patches[0], patches[1]:
                worker = RobotTtsWorker(
                    "127.0.0.1",
                    laptop_fallback=lambda t, b: laptop.put(t),
                    allow_laptop_fallback=False,
                )
                worker._fmt = "simple"
                worker._reachable = True
                srv.state.tts.puts.clear()
                worker.speak("one", blocking=True)
                worker.speak("two", blocking=True)
                worker.shutdown()
                puts = [p for p in srv.state.tts.puts if p.get("tts") in ("one", "two")]
                stamps = [int(p["timestamp"]) for p in puts]
                self.assertEqual(len(stamps), 2)
                self.assertLess(stamps[0], stamps[1])
                self.assertEqual(laptop.qsize(), 0)

    def test_timeout_falls_back_to_laptop(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            laptop: list[str] = []
            with patches[0], patches[1]:
                worker = RobotTtsWorker(
                    "127.0.0.1",
                    laptop_fallback=lambda t, b: laptop.append(t),
                    allow_laptop_fallback=True,
                )
                worker._fmt = "simple"
                worker._reachable = True
                worker._client.read_tts_status = lambda ts: {"status": "run", "timestamp": ts}  # type: ignore[method-assign]
                worker.speak("stuck", blocking=True)
                worker.shutdown()
            self.assertEqual(laptop, ["stuck"])

    def test_stale_attempt_phrase_dropped(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                worker = RobotTtsWorker(
                    "127.0.0.1",
                    laptop_fallback=lambda *_: None,
                    allow_laptop_fallback=False,
                )
                worker._fmt = "simple"
                worker._reachable = True
                srv.state.tts.puts.clear()
                worker.set_attempt_id("a1")
                worker.speak("old", blocking=False, attempt_id="a0")
                worker.set_attempt_id("a2")
                worker.speak("new", blocking=True, attempt_id="a2")
                worker.shutdown()
                texts = [p.get("tts") for p in srv.state.tts.puts]
                self.assertEqual(texts, ["new"])


class RobotVoiceMappingTests(unittest.TestCase):
    def test_name_conversion(self) -> None:
        self.assertEqual(speech_display_name("user_1"), "user one")
        self.assertEqual(enroll_success_phrase("user_3"), "You are registered. Welcome, user three.")

    def test_deny_phrase_minimal_vs_full(self) -> None:
        self.assertEqual(
            deny_phrase(
                detail="minimal",
                deny_kind="other",
                reason="identity_unavailable",
                gallery_empty=True,
                pad_n_valid=8,
            ),
            PHRASE_EMPTY_GALLERY,
        )
        self.assertEqual(
            deny_phrase(
                detail="minimal",
                deny_kind="other",
                reason="identity_unavailable",
                gallery_empty=False,
                pad_n_valid=8,
            ),
            "Access denied.",
        )
        self.assertEqual(
            deny_phrase(detail="minimal", deny_kind="spoof", reason="pad_spoof"),
            "Access denied.",
        )
        self.assertIn(
            "live face",
            deny_phrase(detail="full", deny_kind="spoof", reason="pad_spoof"),
        )
        self.assertEqual(
            deny_phrase(detail="minimal", deny_kind="no_face", reason="no_face"),
            PHRASE_CANNOT_SEE,
        )

    def test_laptop_muted_when_robot_backend_set(self) -> None:
        spoken: list[str] = []

        def robot_speak(text: str, blocking: bool = False) -> None:
            spoken.append(text)

        set_robot_speech_backend(robot_speak, mute_laptop=True)
        with patch("challenge1_tts.speak_laptop_only"):
            speak_instruction("hello", blocking=True)
        self.assertEqual(spoken, ["hello"])


class RobotReachabilityTests(unittest.TestCase):
    def test_battery_check_ignores_versions_400(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                self.assertFalse(client._session.trust_env)
                data = client.require_battery_reachable()
                self.assertEqual(data.get("code"), 0)

    def test_unreachable_battery_error_is_explicit(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.battery_ok = False
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                with self.assertRaises(RuntimeError) as ctx:
                    client.require_battery_reachable()
                msg = str(ctx.exception)
                self.assertIn("devices/battery", msg)
                self.assertIn("status=", msg)

    def test_tts_detect_with_versions_400(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                fmt = detect_tts_format(client)
                self.assertIn(fmt, ("simple", "wrapped"))

    def test_runner_camera_startup_with_partial_api(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                args = SimpleNamespace(
                    camera="robot",
                    robot_ip="127.0.0.1",
                    robot_resolution="640x480",
                    robot_force=False,
                    _session_stop=threading.Event(),
                )
                cap = open_session_camera(args)
                self.assertTrue(cap.isOpened())
                deadline = time.monotonic() + 3.0
                ok, frame = False, None
                while time.monotonic() < deadline:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(ok)
                self.assertIsNotNone(frame)
                worker = RobotTtsWorker(
                    "127.0.0.1",
                    laptop_fallback=lambda t, b: None,
                    allow_laptop_fallback=False,
                    stop_event=args._session_stop,
                )
                self.assertTrue(worker.startup())
                cap.release()
                worker.shutdown()
                self.assertFalse(srv.state.stream_open)


class NeckCenterTests(unittest.TestCase):
    def test_battery_percent_nested_data_field(self) -> None:
        body = {
            "code": 0,
            "data": {"charging": 0, "percent": 93, "voltage": 8071},
            "msg": "success",
        }
        self.assertEqual(parse_battery_percent_json(body), 93.0)

    def test_battery_percent_from_live_robot_body(self) -> None:
        """Exact 192.168.1.10 response shape from field run."""
        raw = (
            '{"code":0,"data":{"charging":0,"percent":93,"voltage":8071},"msg":"success"}'
        )
        import json

        data = json.loads(raw)
        self.assertEqual(parse_battery_percent_json(data), 93.0)

    def test_battery_get_nested_body(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)

            def _bat(_self, _method, _path, **_kwargs):
                from types import SimpleNamespace

                payload = (
                    b'{"code":0,"data":{"charging":0,"percent":93,'
                    b'"voltage":8071},"msg":"success"}'
                )
                return (
                    SimpleNamespace(
                        ok=True,
                        status_code=200,
                        content=payload,
                    ),
                    None,
                )

            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                client.request_ex = (  # type: ignore[method-assign]
                    lambda method, path, **kwargs: _bat(client, method, path, **kwargs)
                )
                pct, err = battery_percent(client)
                self.assertEqual(pct, 93.0)
                self.assertIsNone(err)

    def test_always_puts_even_when_read_shows_center(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.neck_lr = DEFAULT_NECK_CENTER
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                client.require_battery_reachable()
                center_neck(client, target=DEFAULT_NECK_CENTER, settle_s=0)
                self.assertEqual(len(srv.state.servo_puts), 1)

    def test_put_rejected_when_servo_bool_false(self) -> None:
        with FakeYansheeServers() as srv:
            patches = _patch_robot_hosts(srv)

            def fake_put(self, method, path, **kwargs):
                from types import SimpleNamespace

                if method == "PUT" and "servos/angles" in path:
                    payload = (
                        b'{"code":0,"data":{"NeckLR":false},"msg":"success"}'
                    )
                    return (
                        SimpleNamespace(
                            ok=True,
                            status_code=200,
                            content=payload,
                        ),
                        None,
                    )
                return YansheeHttpClient.request_ex(self, method, path, **kwargs)

            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                client.request_ex = fake_put.__get__(client, YansheeHttpClient)  # type: ignore[method-assign]
                from yanshee_neck_center import center_neck

                out = center_neck(client, target=90, settle_s=0)
                self.assertTrue(out["skipped"])

    def test_off_center_one_put(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.neck_lr = 110
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                center_neck(client, target=90, settle_s=0)
                self.assertEqual(len(srv.state.servo_puts), 1)
                angles = srv.state.servo_puts[0]["angles"]
                self.assertEqual(list(angles.keys()), ["NeckLR"])
                self.assertGreaterEqual(srv.state.servo_puts[0]["runtime"], 800)

    def test_low_battery_skips(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.battery_percent = 20
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                out = center_neck(client, target=90, settle_s=0)
                self.assertTrue(out["skipped"])
                self.assertEqual(srv.state.servo_puts, [])

    def test_read_failure_still_puts(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.servo_read_ok = False
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                angle, err = read_neck_lr(client)
                self.assertIsNone(angle)
                self.assertIsNotNone(err)
                out = center_neck(client, target=90, settle_s=0)
                self.assertTrue(out["moved"])
                self.assertEqual(len(srv.state.servo_puts), 1)


class RobotCameraTests(unittest.TestCase):
    def test_refuse_existing_stream_without_force(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.stream_open = True  # another user's open stream
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                client = YansheeHttpClient("127.0.0.1")
                active, url = client.probe_mjpeg_active()
                self.assertTrue(active)
                args = SimpleNamespace(
                    camera="robot",
                    robot_ip="127.0.0.1",
                    robot_resolution="640x480",
                    robot_force=False,
                )
                with self.assertRaises(RuntimeError):
                    open_session_camera(args)

    def test_force_uses_existing_stream(self) -> None:
        with FakeYansheeServers() as srv:
            srv.state.stream_open = True
            patches = _patch_robot_hosts(srv)
            with patches[0], patches[1]:
                args = SimpleNamespace(
                    camera="robot",
                    robot_ip="127.0.0.1",
                    robot_resolution="640x480",
                    robot_force=True,
                    _session_stop=threading.Event(),
                )
                cap = open_session_camera(args)
                self.assertIsInstance(cap, YansheeRobotCapture)
                deadline = time.monotonic() + 3.0
                ok, frm = False, None
                while time.monotonic() < deadline:
                    ok, frm = cap.read()
                    if ok and frm is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(ok)
                cap.release()
                self.assertTrue(srv.state.stream_open)


class RobotTelemetryIntegrationTests(unittest.TestCase):
    def test_final_decision_spoken_once(self) -> None:
        voice = MagicMock()
        tele = AttemptTelemetry(sender=None, logger=None, voice=voice)
        attempt = SimpleNamespace(attempt_id="x", identity=None)
        tele.start(attempt)
        route = SimpleNamespace(decision=SimpleNamespace(value="ACCEPT"), reason="ok")
        route_final = SimpleNamespace(
            decision=SimpleNamespace(value="DENY"), reason="pad_spoof"
        )
        tele.on_route(attempt, route_final)
        voice.on_final.assert_called_once()


if __name__ == "__main__":
    unittest.main()
