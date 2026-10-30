"""Regression: unsupported-pose FACE CAMERA recenter (research E2E)."""

from __future__ import annotations

import unittest

from research_e2e_decision import (
    DEFAULT_MAX_POSE_RECENTERS,
    E2EDecision,
    E2EPhase,
    IdentityState,
    is_unsupported_pose_identity_gap,
    route_after_pad_window,
    summarize_identity,
)
from research_facenet_scrfd_align import reason_is_unsupported_pose
from research_identity_continuity import ContinuityConfig, assess_facenet_continuity
from research_post_c1_recenter import (
    PostC1RecenterConfig,
    PostC1RecenterTracker,
    RecenterStatus,
)


class TestReasonIsUnsupportedPose(unittest.TestCase):
    def test_extreme_yaw_and_interocular(self) -> None:
        self.assertTrue(reason_is_unsupported_pose("extreme_yaw_for_embed:0.786"))
        self.assertTrue(reason_is_unsupported_pose("interocular_too_small:1.97<12.0"))
        self.assertFalse(reason_is_unsupported_pose("opencv_confidence_le_0_fallback"))
        self.assertFalse(reason_is_unsupported_pose("embed_error:boom"))


class FakeClock:
    def __init__(self, t0: float = 0.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


class TestUnsupportedPoseGap(unittest.TestCase):
    def test_windows_3_4_pattern_is_pose_gap(self) -> None:
        # All extreme_yaw invalids, zero FaceNet — like post-R w#3/#4.
        self.assertTrue(
            is_unsupported_pose_identity_gap(
                n_facenet_ok=0,
                unsupported_pose_count=40,
                other_invalid_count=0,
            )
        )

    def test_window8_interocular_collapse_is_pose_gap(self) -> None:
        # w#8: 43× interocular_too_small (collapsed SCRFD eyes on profile).
        self.assertTrue(
            is_unsupported_pose_identity_gap(
                n_facenet_ok=0,
                unsupported_pose_count=43,
                other_invalid_count=0,
            )
        )

    def test_window9_mixed_yaw_and_iod_is_pose_gap(self) -> None:
        self.assertTrue(
            is_unsupported_pose_identity_gap(
                n_facenet_ok=0,
                unsupported_pose_count=43,  # 21 iod + 22 extreme_yaw
                other_invalid_count=0,
            )
        )

    def test_mixed_invalids_not_pose_gap(self) -> None:
        self.assertFalse(
            is_unsupported_pose_identity_gap(
                n_facenet_ok=0,
                unsupported_pose_count=2,
                other_invalid_count=20,
            )
        )

    def test_any_valid_facenet_not_pose_gap(self) -> None:
        self.assertFalse(
            is_unsupported_pose_identity_gap(
                n_facenet_ok=1,
                unsupported_pose_count=30,
                other_invalid_count=0,
            )
        )


class TestUnsupportedPoseRoute(unittest.TestCase):
    def test_real_unavailable_pose_enters_recenter_not_accept(self) -> None:
        idn = summarize_identity([])
        self.assertEqual(idn.state, IdentityState.UNAVAILABLE)
        r = route_after_pad_window(
            pad_state="REAL",
            identity=idn,
            unsupported_pose=True,
            pose_recenter_count=0,
        )
        self.assertEqual(r.phase, E2EPhase.RECENTERING_UNSUPPORTED_POSE)
        self.assertEqual(r.decision, E2EDecision.PENDING)
        self.assertNotEqual(r.decision, E2EDecision.ACCEPT)

    def test_recenter_exhausted_denies(self) -> None:
        idn = summarize_identity([])
        r = route_after_pad_window(
            pad_state="REAL",
            identity=idn,
            unsupported_pose=True,
            pose_recenter_count=DEFAULT_MAX_POSE_RECENTERS,
        )
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertIn("exhausted", r.reason)

    def test_unavailable_without_pose_flag_still_denies(self) -> None:
        idn = summarize_identity([])
        r = route_after_pad_window(
            pad_state="REAL",
            identity=idn,
            unsupported_pose=False,
        )
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "identity_unavailable")

    def test_spoof_never_recenters(self) -> None:
        idn = summarize_identity([])
        r = route_after_pad_window(
            pad_state="SPOOF",
            identity=idn,
            unsupported_pose=True,
        )
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "pad_spoof")


class TestRecenterThenFreshEvidence(unittest.TestCase):
    def test_recenter_success_then_continuity_still_required(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.4, timeout_s=5.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        self.assertEqual(tr.observe(face_count=1, yaw=0.05), RecenterStatus.HOLDING)
        clock.advance(0.45)
        self.assertEqual(tr.observe(face_count=1, yaw=0.05), RecenterStatus.READY)
        # After READY, a single early MATCH must still fail continuity.
        cont = assess_facenet_continuity(
            [{"frame_seq": 1, "l2": 6.5, "cand": "Seif"}],
            window_end_frame_seq=20,
            config=ContinuityConfig(min_valid_facenet=5, min_trailing_match=3),
        )
        self.assertFalse(cont.ok)
        self.assertEqual(cont.status, "insufficient_valid")

    def test_recenter_timeout_fail_closed(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.4, timeout_s=1.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        tr.observe(face_count=1, yaw=0.80)  # still turned
        clock.advance(1.05)
        self.assertEqual(tr.observe(face_count=1, yaw=0.80), RecenterStatus.TIMEOUT)

    def test_subject_switch_after_fresh_window_rejects(self) -> None:
        cont = assess_facenet_continuity(
            [
                {"frame_seq": i, "l2": 5.0, "cand": ("Seif" if i < 3 else "Other")}
                for i in range(6)
            ],
            window_end_frame_seq=6,
        )
        self.assertEqual(cont.status, "identity_switch")

    def test_impostor_high_l2_denies_after_fresh_window(self) -> None:
        idn = summarize_identity(
            [(11.3, "Seif"), (11.5, "Seif"), (11.1, "Seif"), (11.4, "Seif"), (11.2, "Seif")],
            agg_policy="median",
        )
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "unknown_identity")


class TestApplyPadRouteUnsupportedPose(unittest.TestCase):
    def test_live_apply_clears_evidence_and_enters_recenter(self) -> None:
        from live_research_e2e_auth import AttemptState, _apply_pad_route
        from research_e2e_pad import FrozenPadWindowBuffer

        attempt = AttemptState()
        buf = FrozenPadWindowBuffer()
        attempt.unsupported_pose_count = 40
        attempt.other_invalid_count = 0
        attempt.distances_in_window = []  # UNAVAILABLE
        attempt.facenet_eval_diags = [{"frame_seq": 1, "l2": 6.0, "cand": "Seif"}]
        _apply_pad_route(attempt, buf, "REAL", 0.98, n_valid=5, n_frames=40)
        self.assertEqual(attempt.phase, E2EPhase.RECENTERING_UNSUPPORTED_POSE)
        self.assertEqual(attempt.pose_recenter_count, 1)
        self.assertEqual(attempt.distances_in_window, [])
        self.assertEqual(attempt.facenet_eval_diags, [])
        self.assertIsNone(attempt.identity)
        self.assertNotEqual(attempt.last_decision, E2EDecision.ACCEPT)

    def test_interocular_collapse_window_enters_recenter_not_deny(self) -> None:
        """w#8 pattern: all interocular_too_small → FACE CAMERA, not hard DENY."""
        from live_research_e2e_auth import AttemptState, _apply_pad_route
        from research_e2e_pad import FrozenPadWindowBuffer

        attempt = AttemptState()
        buf = FrozenPadWindowBuffer()
        attempt.unsupported_pose_count = 43
        attempt.other_invalid_count = 0
        attempt.distances_in_window = []
        _apply_pad_route(attempt, buf, "REAL", 0.99, n_valid=5, n_frames=43)
        self.assertEqual(attempt.phase, E2EPhase.RECENTERING_UNSUPPORTED_POSE)
        self.assertEqual(attempt.last_decision, E2EDecision.PENDING)
        self.assertNotEqual(attempt.last_reason, "identity_unavailable")


if __name__ == "__main__":
    unittest.main()
