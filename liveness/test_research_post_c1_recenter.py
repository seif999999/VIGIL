"""Regression tests for post-Challenge-1 return-to-center (research E2E)."""

from __future__ import annotations

import unittest

from research_e2e_decision import E2EDecision, E2EPhase, route_after_challenge1
from research_post_c1_recenter import (
    PostC1RecenterConfig,
    PostC1RecenterTracker,
    RecenterStatus,
    pose_is_facing_camera,
)


class FakeClock:
    def __init__(self, t0: float = 0.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


class TestPoseFacing(unittest.TestCase):
    def test_none_and_turned_rejected(self) -> None:
        self.assertFalse(pose_is_facing_camera(None))
        self.assertFalse(pose_is_facing_camera(0.25, max_abs_yaw=0.10))
        self.assertFalse(pose_is_facing_camera(-0.20, max_abs_yaw=0.10))

    def test_frontal_accepted(self) -> None:
        # Matches successful pre-C1 research yaws (~0.07–0.11).
        self.assertTrue(pose_is_facing_camera(0.08, max_abs_yaw=0.10))
        self.assertTrue(pose_is_facing_camera(-0.10, max_abs_yaw=0.10))
        self.assertTrue(pose_is_facing_camera(0.0, max_abs_yaw=0.10))


class TestPostC1RecenterTracker(unittest.TestCase):
    def test_still_yawed_stays_waiting(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.5, timeout_s=5.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        st = tr.observe(face_count=1, yaw=0.35)  # profile after LOOK_LEFT/RIGHT
        self.assertEqual(st, RecenterStatus.WAITING)
        clock.advance(0.6)
        st = tr.observe(face_count=1, yaw=0.35)
        self.assertEqual(st, RecenterStatus.WAITING)
        self.assertNotEqual(st, RecenterStatus.READY)

    def test_frontal_hold_then_ready(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.5, timeout_s=5.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        self.assertEqual(tr.observe(face_count=1, yaw=0.05), RecenterStatus.HOLDING)
        clock.advance(0.49)
        self.assertEqual(tr.observe(face_count=1, yaw=0.05), RecenterStatus.HOLDING)
        clock.advance(0.02)
        self.assertEqual(tr.observe(face_count=1, yaw=0.05), RecenterStatus.READY)

    def test_yaw_break_resets_hold(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.5, timeout_s=5.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        tr.observe(face_count=1, yaw=0.02)
        clock.advance(0.4)
        tr.observe(face_count=1, yaw=0.02)
        # Turn away mid-hold (user still looking left).
        self.assertEqual(tr.observe(face_count=1, yaw=0.40), RecenterStatus.WAITING)
        clock.advance(0.2)
        self.assertEqual(tr.observe(face_count=1, yaw=0.02), RecenterStatus.HOLDING)
        clock.advance(0.5)
        self.assertEqual(tr.observe(face_count=1, yaw=0.02), RecenterStatus.READY)

    def test_timeout_fail_closed(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.5, timeout_s=2.0, max_abs_yaw=0.10),
            clock=clock,
        )
        tr.start()
        tr.observe(face_count=1, yaw=0.40)
        clock.advance(2.01)
        self.assertEqual(tr.observe(face_count=1, yaw=0.40), RecenterStatus.TIMEOUT)

    def test_no_face_does_not_ready(self) -> None:
        clock = FakeClock()
        tr = PostC1RecenterTracker(
            config=PostC1RecenterConfig(hold_s=0.1, timeout_s=5.0),
            clock=clock,
        )
        tr.start()
        self.assertEqual(tr.observe(face_count=0, yaw=0.0), RecenterStatus.WAITING)
        clock.advance(0.2)
        self.assertEqual(tr.observe(face_count=2, yaw=0.0), RecenterStatus.WAITING)


class TestRouteAfterChallenge1Recenter(unittest.TestCase):
    def test_gesture_ok_enters_recenter_not_immediate_pad(self) -> None:
        r = route_after_challenge1(succeeded_gesture=True, fail_reason="NONE")
        self.assertEqual(r.phase, E2EPhase.RECENTERING_POST_C1)
        self.assertEqual(r.decision, E2EDecision.PENDING)
        self.assertNotEqual(r.phase, E2EPhase.COLLECTING_POST_C1_PAD)
        self.assertNotEqual(r.decision, E2EDecision.ACCEPT)

    def test_gesture_fail_still_deny(self) -> None:
        r = route_after_challenge1(succeeded_gesture=False, fail_reason="TIMEOUT")
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.phase, E2EPhase.DENY)


if __name__ == "__main__":
    unittest.main()
