"""Regression: early-single-match ACCEPT and subject-switch fail closed."""

from __future__ import annotations

import unittest

from research_e2e_decision import (
    E2EDecision,
    IdentityState,
    route_after_pad_window,
    summarize_identity,
)
from research_identity_continuity import ContinuityConfig, assess_facenet_continuity


class TestContinuityGate(unittest.TestCase):
    def test_window5_pattern_one_early_match_then_invalids_rejected(self) -> None:
        """Post-R-reset w#5/#6: 1 valid MATCH, then 23–27 invalids omitted."""
        evals = [{"frame_seq": 106, "l2": 7.92, "cand": "Seif"}]
        # Invalid frames are omitted from the valid-eval list (as in live E2E).
        cont = assess_facenet_continuity(
            evals,
            window_end_frame_seq=129,
            config=ContinuityConfig(min_valid_facenet=5, min_trailing_match=3),
        )
        self.assertFalse(cont.ok)
        self.assertEqual(cont.status, "insufficient_valid")

        # Without continuity, min agg would still recognize (UNCERTAIN zone,
        # 6.0 <= 7.92 < 9.0) on the single distance.
        idn = summarize_identity([(7.92, "Seif")])
        self.assertEqual(idn.state, IdentityState.UNCERTAIN)
        self.assertTrue(idn.recognized)
        # With forced UNAVAILABLE (as live_research applies), DENY.
        blocked = summarize_identity([])  # empty after continuity / no valid trail
        self.assertEqual(blocked.state, IdentityState.UNAVAILABLE)
        r = route_after_pad_window(pad_state="REAL", identity=blocked)
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_healthy_window_passes(self) -> None:
        evals = [
            {"frame_seq": 10 + i, "l2": 6.5 + 0.1 * i, "cand": "Seif"}
            for i in range(6)
        ]
        cont = assess_facenet_continuity(
            evals,
            window_end_frame_seq=16,
            config=ContinuityConfig(min_valid_facenet=5, min_trailing_match=3),
        )
        self.assertTrue(cont.ok, cont.reason)

    def test_trailing_unknown_rejects(self) -> None:
        evals = [
            {"frame_seq": 1, "l2": 5.0, "cand": "Seif"},
            {"frame_seq": 2, "l2": 5.1, "cand": "Seif"},
            {"frame_seq": 3, "l2": 5.2, "cand": "Seif"},
            {"frame_seq": 4, "l2": 5.3, "cand": "Seif"},
            {"frame_seq": 5, "l2": 10.5, "cand": "Seif"},  # trailing UNKNOWN
        ]
        cont = assess_facenet_continuity(evals, window_end_frame_seq=5)
        self.assertFalse(cont.ok)
        self.assertEqual(cont.status, "trailing_mismatch")

    def test_identity_switch_rejects(self) -> None:
        evals = [
            {"frame_seq": i, "l2": 5.0, "cand": ("Seif" if i < 3 else "Other")}
            for i in range(6)
        ]
        cont = assess_facenet_continuity(evals, window_end_frame_seq=6)
        self.assertEqual(cont.status, "identity_switch")

    def test_stale_tail_after_face_lost(self) -> None:
        evals = [
            {"frame_seq": 100 + i, "l2": 6.0, "cand": "Seif"} for i in range(5)
        ]
        # Window ends much later with no new FaceNet (face disappeared).
        cont = assess_facenet_continuity(
            evals,
            window_end_frame_seq=130,
            config=ContinuityConfig(
                min_valid_facenet=5, min_trailing_match=3, max_tail_age_frames=8
            ),
        )
        self.assertEqual(cont.status, "stale_tail")

    def test_duplicate_camera_frames_do_not_satisfy_min_valid(self) -> None:
        # Five raw evals, but identical crop hash / L2+norm → one independent.
        evals = [
            {
                "frame_seq": i,
                "l2": 6.5,
                "embed_norm": 12.1,
                "cand": "Seif",
                "crop_sha256_12": "deadbeefcafe",
            }
            for i in range(1, 6)
        ]
        cont = assess_facenet_continuity(evals, window_end_frame_seq=5)
        self.assertFalse(cont.ok)
        self.assertEqual(cont.status, "insufficient_independent")
        self.assertEqual(cont.n_independent, 1)

    def test_distinct_hashes_count_as_independent(self) -> None:
        evals = [
            {
                "frame_seq": i,
                "l2": 6.0 + 0.1 * i,
                "embed_norm": 12.0 + 0.05 * i,
                "cand": "Seif",
                "crop_sha256_12": f"hash{i:02d}xxxxxx",
            }
            for i in range(1, 7)
        ]
        cont = assess_facenet_continuity(evals, window_end_frame_seq=6)
        self.assertTrue(cont.ok, cont.reason)
        self.assertEqual(cont.n_independent, 6)


if __name__ == "__main__":
    unittest.main()
