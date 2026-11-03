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
        for _ in range(20):
            cap.read()
        cap.release()
        self.assertGreater(prof._dup_reads, 0)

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
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        assert frame is not None
        self.assertGreater(int(frame[0, 0, 0]), 1)


if __name__ == "__main__":
    unittest.main()
