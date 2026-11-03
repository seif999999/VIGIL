"""Tests for decoupled research E2E display loop."""

from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research_e2e_display import HudSnapshot, ResearchDisplayLoop


class DisplayLoopTests(unittest.TestCase):
    def test_display_runs_faster_than_slow_publish(self) -> None:
        frames = {"n": 0}
        imshows = {"n": 0}
        stop = threading.Event()

        class Cap:
            def read(self):
                frames["n"] += 1
                if frames["n"] > 400:
                    stop.set()
                return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def draw_hud(*_a, **_k):
            return None

        def poll(_ms):
            return -1

        loop = ResearchDisplayLoop(
            cap=Cap(),
            window="test",
            draw_hud_fn=draw_hud,
            poll_key_fn=poll,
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

    def test_suspend_stops_reads(self) -> None:
        reads = {"n": 0}

        class Cap:
            def read(self):
                reads["n"] += 1
                time.sleep(0.01)
                return True, np.zeros((8, 8, 3), dtype=np.uint8)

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
