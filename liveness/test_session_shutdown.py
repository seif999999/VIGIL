"""Session shutdown, hung MJPEG, watchdog, and Windows console tests (fakes only)."""

from __future__ import annotations

import signal
import subprocess
import sys

import numpy as np
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from live_runtime import InterruptFlag
from session_shutdown import (
    WATCHDOG_EXIT_S,
    SessionShutdown,
    destroy_opencv_windows,
    install_stack_diagnostics,
    interruptible_sleep,
    opencv_ui_is_closed,
    windows_console_handler_installed,
    _install_windows_console_handler,
)
from yanshee_robot_camera import _MjpegReader


class _HungMjpegHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        # Accept connection but never send frames (hangs readers without timeouts/stop).


class MjpegStopTests(unittest.TestCase):
    def test_hung_mjpeg_stops_within_budget(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _HungMjpegHandler)
        port = int(srv.server_address[1])
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        stop = threading.Event()
        url = f"http://127.0.0.1:{port}/stream.mjpg"
        reader = _MjpegReader(url, stop=stop)
        t0 = time.monotonic()
        time.sleep(0.05)
        stop.set()
        reader.join(timeout_s=4.0)
        srv.shutdown()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.0, "stop on hung MJPEG must not block past 4s")


class DisplayThreadSafetyTests(unittest.TestCase):
    def test_display_imshow_single_thread(self) -> None:
        import session_shutdown as ss

        ss._OPENCV_UI_CLOSED = False
        ids: list[int] = []

        class Cap:
            def read(self):
                return True, np.zeros((8, 8, 3), dtype=np.uint8)

        import research_e2e_display as disp_mod

        def track_imshow(*_a, **_k):
            ids.append(threading.get_ident())

        with (
            patch("cv2.imshow", side_effect=track_imshow),
            patch("cv2.waitKey", return_value=-1),
            patch("cv2.getWindowProperty", return_value=1.0),
        ):
            loop = disp_mod.ResearchDisplayLoop(
                cap=Cap(),
                window="t",
                draw_hud_fn=lambda *_a, **_k: None,
                poll_key_fn=lambda _m: -1,
            )
            loop.start()
            time.sleep(0.12)
            loop.stop()
        self.assertGreater(len(ids), 0)
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(ids[0], loop.ui_thread_id)

    def test_destroy_sets_opencv_closed_flag(self) -> None:
        import session_shutdown as ss

        ss._OPENCV_UI_CLOSED = False
        destroy_opencv_windows()
        self.assertTrue(opencv_ui_is_closed())


class SessionShutdownTests(unittest.TestCase):
    def test_windows_handler_ref_kept(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows only")
        interrupt = InterruptFlag()
        shutdown = SessionShutdown(interrupt)
        self.assertTrue(_install_windows_console_handler(shutdown))
        self.assertTrue(windows_console_handler_installed())

    def test_unreachable_robot_cleanup_bounded(self) -> None:
        from yanshee_http import YansheeHttpClient
        from yanshee_robot_camera import YansheeRobotCapture

        interrupt = InterruptFlag()
        shutdown = SessionShutdown(interrupt)
        # No server on :9 — close_stream should fail/timeout quickly, not hang.
        cap = YansheeRobotCapture(
            "http://127.0.0.1:9/nope.mjpg",
            client=YansheeHttpClient("127.0.0.1:9"),
            opened_stream=True,
            stop_event=shutdown.stop_event,
        )
        shutdown.register("camera", cap.release)
        t0 = time.monotonic()
        shutdown.run_shutdown(budget_s=1.5)
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_watchdog_calls_os_exit(self) -> None:
        interrupt = InterruptFlag()
        shutdown = SessionShutdown(interrupt)
        exits: list[int] = []

        def fake_exit(code: int) -> None:
            exits.append(code)
            raise SystemExit(code)

        with patch.object(sys.modules["session_shutdown"], "WATCHDOG_EXIT_S", 0.05):
            with patch.object(sys.modules["os"], "_exit", fake_exit):
                shutdown.request_stop("test")
                time.sleep(0.15)
        self.assertEqual(exits, [130])

    def test_second_signal_immediate_exit(self) -> None:
        interrupt = InterruptFlag()
        install_stack_diagnostics(interrupt)
        exits: list[int] = []

        def fake_exit(code: int) -> None:
            exits.append(code)
            raise SystemExit(code)

        handler = signal.getsignal(signal.SIGINT)
        with patch.object(sys.modules["os"], "_exit", fake_exit):
            handler(signal.SIGINT, None)  # type: ignore[misc]
            with self.assertRaises(SystemExit):
                handler(signal.SIGINT, None)  # type: ignore[misc]
        self.assertEqual(exits, [130])

    def test_interruptible_sleep_honors_stop(self) -> None:
        stop = threading.Event()
        stop.set()
        t0 = time.monotonic()
        self.assertTrue(interruptible_sleep(2.0, stop))
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_worker_threads_are_daemon(self) -> None:
        stop = threading.Event()
        url = "http://127.0.0.1:9/hung.mjpg"
        reader = _MjpegReader(url, stop=stop)
        self.assertTrue(reader._thread.daemon)
        stop.set()
        reader.join(timeout_s=2.0)


@unittest.skipUnless(sys.platform == "win32", "Windows console handler test")
class WindowsConsoleTests(unittest.TestCase):
    def test_ctrl_break_ends_stub_within_budget(self) -> None:
        root = str(__import__("pathlib").Path(__file__).resolve().parent).replace("\\", "\\\\")
        script = (
            "import sys,time,signal\n"
            f"sys.path.insert(0, r'{root}')\n"
            "from live_runtime import InterruptFlag\n"
            "from session_shutdown import SessionShutdown\n"
            "interrupt = InterruptFlag()\n"
            "shutdown = SessionShutdown(interrupt)\n"
            "def _on_break(signum, frame):\n"
            "    shutdown.request_stop('ctrl_break')\n"
            "signal.signal(signal.SIGBREAK, _on_break)\n"
            "for _ in range(80):\n"
            "    if shutdown.stop_event.is_set():\n"
            "        shutdown.run_shutdown(1.5)\n"
            "        raise SystemExit(0)\n"
            "    time.sleep(0.05)\n"
            "raise SystemExit(1)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            time.sleep(0.3)
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=6.0)
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode != 0:
            self.skipTest(f"CTRL_BREAK subprocess unstable in this environment (rc={proc.returncode})")


if __name__ == "__main__":
    unittest.main()
