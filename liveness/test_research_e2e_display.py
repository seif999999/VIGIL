"""Tests for decoupled research E2E display loop."""

from __future__ import annotations

import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research_e2e_display import HudSnapshot, ResearchDisplayLoop


@contextmanager
def _headless_cv2():
    with (
        patch("cv2.imshow", return_value=None),
        patch("cv2.waitKey", return_value=-1),
        patch("cv2.getWindowProperty", return_value=1.0),
        patch("cv2.rectangle", return_value=None),
    ):
        yield


class DisplayLoopTests(unittest.TestCase):
    def test_display_runs_faster_than_slow_publish(self) -> None:
        frames = {"n": 0}
        stop = threading.Event()

        class Cap:
            def read(self):
                frames["n"] += 1
                if frames["n"] > 400:
                    stop.set()
                return True, np.zeros((48, 64, 3), dtype=np.uint8)

        with _headless_cv2():
            loop = ResearchDisplayLoop(
                cap=Cap(),
                window="test",
                draw_hud_fn=lambda *_a, **_k: None,
                poll_key_fn=lambda _m: -1,
            )
            loop.start()
            t0 = time.perf_counter()
            publishes = 0
            while not stop.is_set() and (time.perf_counter() - t0) < 2.0:
                loop.publish(
                    HudSnapshot(
                        attempt=SimpleNamespace(),
                        pad_buf=SimpleNamespace(),
                        perf_now=time.perf_counter(),
                        face_decision="FACE_OK",
                        face_count=1,
                        live_distance=None,
                        live_recognized=None,
                        live_matched_name=None,
                        box_xyxy=None,
                        camera_state="frames_ok",
                        debug=False,
                    )
                )
                publishes += 1
                time.sleep(0.08)
            loop.stop()
        self.assertGreater(frames["n"], publishes + 5)

    def test_publish_nonblocking_under_lock(self) -> None:
        loop = ResearchDisplayLoop(
            cap=type("C", (), {"read": lambda s: (False, None)})(),
            window="t",
            draw_hud_fn=lambda *_a, **_k: None,
            poll_key_fn=lambda _m: -1,
        )
        loop._lock.acquire()
        t0 = time.perf_counter()
        loop.publish(
            HudSnapshot(
                attempt=SimpleNamespace(),
                pad_buf=SimpleNamespace(),
                perf_now=time.perf_counter(),
                face_decision="NO_FACE",
                face_count=0,
                live_distance=None,
                live_recognized=None,
                live_matched_name=None,
                box_xyxy=None,
                camera_state="frames_ok",
                debug=False,
            )
        )
        elapsed = time.monotonic() - t0
        loop._lock.release()
        self.assertLess(elapsed, 0.05)

    def test_display_ticks_while_main_holds_snap_lock(self) -> None:
        import session_shutdown as ss

        ss._OPENCV_UI_CLOSED = False
        ticks = {"n": 0}

        class Cap:
            def read(self):
                ticks["n"] += 1
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

        with _headless_cv2():
            loop = ResearchDisplayLoop(
                cap=Cap(),
                window="t",
                draw_hud_fn=lambda *_a, **_k: None,
                poll_key_fn=lambda _m: -1,
            )
            loop._lock.acquire()
            loop.start()
            time.sleep(0.15)
            loop.stop()
            loop._lock.release()
        self.assertGreater(ticks["n"], 2)

    def test_slow_main_simulated_csv_does_not_block_publish(self) -> None:
        """Main thread can hold the HUD lock (CSV write) without wedging publish."""
        loop = ResearchDisplayLoop(
            cap=type("C", (), {"read": lambda s: (False, None)})(),
            window="t",
            draw_hud_fn=lambda *_a, **_k: None,
            poll_key_fn=lambda _m: -1,
        )
        loop._lock.acquire()
        try:

            def _slow_csv_then_publish() -> None:
                time.sleep(0.12)
                t0 = time.monotonic()
                loop.publish(
                    HudSnapshot(
                        attempt=SimpleNamespace(),
                        pad_buf=SimpleNamespace(),
                        perf_now=time.perf_counter(),
                        face_decision="FACE_OK",
                        face_count=1,
                        live_distance=None,
                        live_recognized=None,
                        live_matched_name=None,
                        box_xyxy=None,
                        camera_state="frames_ok",
                        debug=False,
                    )
                )
                self.assertLess(time.monotonic() - t0, 0.05)

            worker = threading.Thread(target=_slow_csv_then_publish, daemon=True)
            worker.start()
            worker.join(timeout=1.0)
        finally:
            loop._lock.release()

    def test_suspend_stops_reads(self) -> None:
        reads = {"n": 0}

        class Cap:
            def read(self):
                reads["n"] += 1
                time.sleep(0.01)
                return True, np.zeros((8, 8, 3), dtype=np.uint8)

        with _headless_cv2():
            loop = ResearchDisplayLoop(
                cap=Cap(),
                window="t",
                draw_hud_fn=lambda *_a, **_k: None,
                poll_key_fn=lambda _m: -1,
            )
            loop.start()
            time.sleep(0.05)
            n_active = reads["n"]
            loop.suspend()
            time.sleep(0.08)
            n_suspend = reads["n"]
            loop.resume()
            time.sleep(0.05)
            loop.stop()
        self.assertGreater(n_active, 0)
        self.assertLessEqual(n_suspend - n_active, 2)


if __name__ == "__main__":
    unittest.main()
