"""Tests for research E2E session profiler (synthetic)."""

from __future__ import annotations

import time
import unittest

from research_e2e_perf import LatestFrameReader, SessionProfiler


class SessionProfilerTests(unittest.TestCase):
    def test_disabled_is_noop(self) -> None:
        p = SessionProfiler(False)
        with p.stage("scrfd"):
            time.sleep(0.001)
        self.assertIn("disabled", p.report())

    def test_records_stage_ms(self) -> None:
        p = SessionProfiler(True)
        with p.stage("scrfd"):
            time.sleep(0.02)
        rep = p.report()
        self.assertIn("scrfd", rep)
        self.assertIn("med=", rep)

    def test_dup_reads_drop_with_latest_reader(self) -> None:
        import numpy as np

        class StaleCap:
            """Simulates OpenCV backlog: many reads return the same pixel fingerprint."""

            def __init__(self) -> None:
                self.reads = 0

            def read(self):
                self.reads += 1
                f = np.zeros((4, 4, 3), dtype=np.uint8)
                return True, f

        prof = SessionProfiler(True)
        cap = LatestFrameReader(StaleCap(), profiler=prof)
        last = 0
        for _ in range(20):
            _ok, _frame, seq = cap.read()
            if seq > last:
                last = seq
        cap.release()
        self.assertGreater(prof._stale_seq_skips, 0)

    def test_latest_frame_reader_drops_backlog(self) -> None:
        import numpy as np

        class SlowCap:
            def __init__(self) -> None:
                self.n = 0

            def read(self):
                self.n += 1
                f = np.full((8, 8, 3), self.n, dtype=np.uint8)
                time.sleep(0.01)
                return True, f

        cap = LatestFrameReader(SlowCap())
        time.sleep(0.08)
        ok, frame, seq = cap.read()
        cap.release()
        self.assertTrue(ok)
        assert frame is not None
        self.assertGreater(int(frame[0, 0, 0]), 1)
        self.assertGreater(seq, 0)

    def test_wait_for_new_frame_warns_on_stall(self) -> None:
        import numpy as np

        class StaticCap:
            def read(self):
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

        cap = LatestFrameReader(StaticCap())
        try:
            time.sleep(0.05)
            _ok, _frm, seq0 = cap.read()
            cap._stop.set()
            _ok2, _f2, seq1 = cap.wait_for_new_frame(seq0, timeout_s=0.15)
            self.assertFalse(_ok2)
            self.assertEqual(seq1, seq0)
        finally:
            cap.release()

    def test_auth_eval_fps_only_in_window(self) -> None:
        p = SessionProfiler(True)
        p.set_auth_window_active(False)
        p.note_auth_eval_frame()
        p.set_auth_window_active(True)
        for _ in range(5):
            p.note_auth_eval_frame()
            time.sleep(0.01)
        rep = p.report()
        self.assertIn("auth windows only", rep)
        self.assertIn("eval_fps", rep)


if __name__ == "__main__":
    unittest.main()
