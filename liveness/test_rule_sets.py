"""Unit tests for S2 B2 vs S2+ rule-set decision helpers."""

from __future__ import annotations

import unittest

import numpy as np

from challenge1_pose import HeadDirection, PoseProxies, pose_from_landmarks
from research_rule_sets import (
    B2_STEP_TIMEOUT_MS,
    PLUS_STEP_TIMEOUT_MS,
    REASON_B2_FACE_CHANGED,
    REASON_PLUS_FACE_CHANGED,
    VERDICT_ACCEPT,
    VERDICT_DENY,
    C1ConsumedFrame,
    C1OnlineVerdictTracker,
    gallery_matrices_for_same_face,
    verdict_from_step_frames,
)


def _lm(yaw: float) -> np.ndarray:
    return np.array(
        [[-1, 0], [1, 0], [yaw * 2.0, 1.0], [-0.8, 2.0], [0.8, 2.0]],
        dtype=np.float64,
    )


def _pose(yaw: float) -> PoseProxies:
    p = pose_from_landmarks(_lm(yaw))
    assert p is not None
    return p


def _motion_frames(
    direction: HeadDirection,
    *,
    yaws: list[float],
    ms_step: float = 200.0,
    phase: str = "WAIT_MOVE",
) -> list[C1ConsumedFrame]:
    baseline = _pose(0.0)
    out: list[C1ConsumedFrame] = []
    for i, yaw in enumerate(yaws):
        out.append(
            C1ConsumedFrame(
                elapsed_ms=(i + 1) * ms_step,
                phase=phase if i < len(yaws) - 1 else "HOLD",
                face_count=1,
                tracking_ok=True,
                direction=direction,
                baseline=baseline,
                pose=_pose(yaw),
                embedding=None,
            )
        )
    return out


def _gallery(*, alice: bool = True, bob: bool = False) -> dict[str, np.ndarray]:
    alice_v = np.zeros(128, dtype=np.float64)
    alice_v[0] = 1.0
    bob_v = np.zeros(128, dtype=np.float64)
    bob_v[1] = 1.0
    mats: dict[str, np.ndarray] = {}
    if alice:
        mats["alice"] = alice_v.reshape(1, -1)
    if bob:
        mats["bob"] = bob_v.reshape(1, -1)
    return mats


class RuleSetGestureTests(unittest.TestCase):
    def test_b2_accepts_wrong_way_then_target_within_10s(self) -> None:
        # LEFT: brief wrong-sign yaw then sufficient +yaw for hold.
        frames = _motion_frames(
            HeadDirection.LOOK_LEFT,
            yaws=[0.0, -0.15, 0.14, 0.14, 0.14, 0.14, 0.14],
        )
        v = verdict_from_step_frames(
            frames,
            expected_identity="alice",
            matrices=_gallery(),
            hold_ms=400.0,
        )
        self.assertEqual(v.verdict_b2, VERDICT_ACCEPT)
        self.assertEqual(v.verdict_plus, VERDICT_DENY)
        self.assertIn("wrong_direction", v.verdict_plus_reason)

    def test_plus_rejects_wrong_direction_same_motion(self) -> None:
        frames = _motion_frames(
            HeadDirection.LOOK_LEFT,
            yaws=[0.0, -0.15, 0.14, 0.14, 0.14, 0.14, 0.14],
        )
        v = verdict_from_step_frames(frames, expected_identity="alice", matrices=_gallery())
        self.assertEqual(v.verdict_plus, VERDICT_DENY)

    def test_b2_rejects_at_10_5s_plus_still_open(self) -> None:
        baseline = _pose(0.0)
        frames: list[C1ConsumedFrame] = []
        for i in range(52):
            frames.append(
                C1ConsumedFrame(
                    elapsed_ms=(i + 1) * 200.0,
                    phase="WAIT_MOVE",
                    face_count=1,
                    tracking_ok=True,
                    direction=HeadDirection.LOOK_LEFT,
                    baseline=baseline,
                    pose=_pose(0.02),
                    embedding=None,
                )
            )
        for extra_ms, yaw in ((10600.0, 0.14), (10800.0, 0.14), (11000.0, 0.14), (11200.0, 0.14)):
            frames.append(
                C1ConsumedFrame(
                    elapsed_ms=extra_ms,
                    phase="HOLD",
                    face_count=1,
                    tracking_ok=True,
                    direction=HeadDirection.LOOK_LEFT,
                    baseline=baseline,
                    pose=_pose(yaw),
                    embedding=None,
                )
            )
        self.assertGreater(frames[-1].elapsed_ms, B2_STEP_TIMEOUT_MS)
        self.assertLess(frames[-1].elapsed_ms, PLUS_STEP_TIMEOUT_MS)
        v = verdict_from_step_frames(frames, expected_identity="alice", matrices=_gallery())
        self.assertEqual(v.verdict_b2, VERDICT_DENY)
        self.assertEqual(v.verdict_plus, VERDICT_ACCEPT)

    def test_both_reject_multiple_faces(self) -> None:
        base = _motion_frames(HeadDirection.LOOK_LEFT, yaws=[0.14, 0.14])
        base[1].face_count = 2
        v = verdict_from_step_frames(base, expected_identity="alice", matrices=_gallery())
        self.assertEqual(v.verdict_b2, VERDICT_DENY)
        self.assertEqual(v.verdict_plus, VERDICT_DENY)
        self.assertIn("multiple_faces", v.verdict_b2_reason)

    def test_both_reject_face_lost(self) -> None:
        base = _motion_frames(HeadDirection.LOOK_LEFT, yaws=[0.14, 0.14])
        base[1].face_count = 0
        v = verdict_from_step_frames(base, expected_identity="alice", matrices=_gallery())
        self.assertIn("face_lost", v.verdict_b2_reason)

    def test_both_reject_changed_face(self) -> None:
        base = _motion_frames(HeadDirection.LOOK_LEFT, yaws=[0.14, 0.14, 0.14, 0.14])
        bob = np.zeros(128, dtype=np.float64)
        bob[1] = 1.0
        base[1].embedding = bob
        base[2].embedding = bob  # 12-14: S2+ needs 2 consecutive bad frames
        mats = _gallery(alice=True, bob=True)
        v = verdict_from_step_frames(base, expected_identity="alice", matrices=mats)
        self.assertEqual(v.verdict_b2, VERDICT_DENY)
        self.assertEqual(v.verdict_plus, VERDICT_DENY)
        self.assertIn(REASON_B2_FACE_CHANGED, v.verdict_b2_reason)
        self.assertIn(REASON_PLUS_FACE_CHANGED, v.verdict_plus_reason)

    def test_shadow_keeps_plus_fail_and_returns_both_verdicts(self) -> None:
        clock_t = [0.0]

        def clock() -> float:
            return clock_t[0]

        tracker = C1OnlineVerdictTracker(
            direction=HeadDirection.LOOK_LEFT,
            expected_identity="alice",
            enrollment_index={"matrices": _gallery()},
            enrollments=None,
            shadow=True,
            hold_ms=400.0,
            step_timer_t0=0.0,
            clock=clock,
        )
        tracker.set_baseline(_pose(0.0))
        clock_t[0] = 0.2
        tracker.observe(
            phase="WAIT_MOVE",
            face_count=1,
            pose=_pose(-0.12),
            embedding=None,
        )
        self.assertEqual(tracker.plus_first_fail_reason, "wrong_direction")
        for step, yaw in enumerate([0.14, 0.14, 0.14, 0.14], start=1):
            clock_t[0] = step * 0.45
            tracker.observe(
                phase="HOLD",
                face_count=1,
                pose=_pose(yaw),
                embedding=None,
            )
        dv = tracker.finalize()
        self.assertEqual(dv.verdict_plus, VERDICT_DENY)
        self.assertEqual(dv.verdict_b2, VERDICT_ACCEPT)
        self.assertEqual(dv.plus_first_fail_reason, "wrong_direction")

    def test_turned_embeddings_included_for_expected_user(self) -> None:
        enrollments = {
            "identities": {
                "alice": {
                    "embeddings": [np.zeros(128).tolist()],
                    "turned_embeddings": {
                        "left": [np.ones(128).tolist()],
                        "right": [],
                    },
                }
            }
        }
        idx = {"matrices": {"alice": np.zeros((1, 128))}}
        mats = gallery_matrices_for_same_face(idx, enrollments, "alice")
        self.assertEqual(mats["alice"].shape[0], 2)


class FinalizeWithSessionReasonTests(unittest.TestCase):
    """12-12: S2+ wrong_direction seen before a failed live session must stay the S2+ reason."""

    def _tracker(self):
        from research_rule_sets import C1OnlineVerdictTracker
        t = C1OnlineVerdictTracker(direction=HeadDirection.LOOK_RIGHT, expected_identity=None,
                                   enrollment_index=None, enrollments=None,
                                   same_face_enabled=False, shadow=True)
        t.set_baseline(PoseProxies(yaw=-0.05, pitch=0.5, interocular=50, face_height=40))
        return t

    def test_wrong_direction_kept_when_session_fails(self):
        t = self._tracker()
        for y in (-0.03, 0.22, 0.54):  # subject turns LEFT on a RIGHT challenge
            t.observe(phase="WAIT_MOVE", face_count=1, embedding=None,
                      pose=PoseProxies(yaw=y, pitch=0.5, interocular=50, face_height=40))
        v = t.finalize_with_session(gesture_ok=False, fail_reason="CAMERA_DISCONNECTED")
        self.assertEqual((v.verdict_b2, v.verdict_plus), ("DENY", "DENY"))
        self.assertEqual(v.verdict_b2_reason, "challenge1_failed:camera_disconnected")
        self.assertEqual(v.verdict_plus_reason, "challenge1_failed:wrong_direction")
        self.assertEqual(v.plus_first_fail_reason, "wrong_direction")

    def test_no_plus_rule_keeps_session_reason(self):
        t = self._tracker()
        v = t.finalize_with_session(gesture_ok=False, fail_reason="TIMEOUT")
        self.assertEqual(v.verdict_plus_reason, "challenge1_failed:timeout")
        self.assertEqual(v.plus_first_fail_reason, "")


class ShadowSameFaceNoAbortTests(unittest.TestCase):
    """12-13: shadow records the full turn; a same-face blip is denied at finalize."""

    def _run(self, gesture_ok: bool, fail_reason: str):
        t = [0.0]
        tr = C1OnlineVerdictTracker(
            direction=HeadDirection.LOOK_LEFT, expected_identity="alice",
            enrollment_index={"matrices": _gallery(alice=True, bob=True)},
            enrollments=None, shadow=True, step_timer_t0=0.0, clock=lambda: t[0])
        tr.set_baseline(_pose(0.0))
        alice = np.zeros(128); alice[0] = 1.0
        bob = np.zeros(128); bob[1] = 1.0
        aborts = []
        for i, emb in enumerate([alice, bob, bob, alice]):
            t[0] = (i + 1) * 0.3
            aborts.append(tr.observe(phase="WAIT_MOVE", face_count=1,
                                     pose=_pose(0.14), embedding=emb))
        return aborts, tr.finalize_with_session(gesture_ok=gesture_ok, fail_reason=fail_reason)

    def test_live_abort_dropped_in_shadow(self):
        from research_e2e_challenge1 import _shadow_live_abort_reason
        aborts, _v = self._run(True, "NONE")
        b2, plus = aborts[1]
        self.assertIn("b2_face_changed", b2)
        self.assertIsNone(_shadow_live_abort_reason(b2 or plus))
        self.assertEqual(_shadow_live_abort_reason("challenge1_failed:multiple_faces"),
                         "challenge1_failed:multiple_faces")

    def test_gesture_ok_still_denied_both(self):
        _a, v = self._run(True, "NONE")
        self.assertEqual((v.verdict_b2, v.verdict_plus), (VERDICT_DENY, VERDICT_DENY))
        self.assertIn(REASON_B2_FACE_CHANGED, v.verdict_b2_reason)
        self.assertEqual(v.plus_first_fail_reason, REASON_PLUS_FACE_CHANGED)
        self.assertAlmostEqual(v.plus_first_fail_ms, 900.0)  # 2nd consecutive bad frame

    def test_gesture_fail_keeps_face_reason(self):
        _a, v = self._run(False, "TIMEOUT")
        self.assertIn(REASON_B2_FACE_CHANGED, v.verdict_b2_reason)
        self.assertIn(REASON_PLUS_FACE_CHANGED, v.verdict_plus_reason)


class PlusRules1214Tests(unittest.TestCase):
    """12-14 S2+ only: consecutive same-face frames, face-scale jump; B2 unchanged."""

    def _frames(self, n=8, yaw=0.14):
        fr = _motion_frames(HeadDirection.LOOK_LEFT, yaws=[yaw] * n)
        a = np.zeros(128); a[0] = 1.0
        for f in fr:
            f.embedding = a.copy()
            f.face_wh = (100.0, 120.0)
        return fr

    def test_single_blink_frame_denies_b2_only(self):
        fr = self._frames()
        bob = np.zeros(128); bob[1] = 1.0
        fr[3].embedding = bob
        v = verdict_from_step_frames(fr, expected_identity="alice",
                                     matrices=_gallery(alice=True, bob=True))
        self.assertEqual(v.verdict_b2, VERDICT_DENY)
        self.assertIn(REASON_B2_FACE_CHANGED, v.verdict_b2_reason)
        self.assertNotIn("face_changed", v.verdict_plus_reason)

    def test_face_scale_jump_denies_plus_only(self):
        from research_rule_sets import REASON_PLUS_FACE_SCALE
        fr = self._frames()
        for f in fr[5:]:
            f.face_wh = (130.0, 160.0)  # 1.30x / 1.33x like a rotated print
        v = verdict_from_step_frames(fr, expected_identity="alice", matrices=_gallery())
        self.assertEqual(v.verdict_plus, VERDICT_DENY)
        self.assertIn(REASON_PLUS_FACE_SCALE, v.verdict_plus_reason)
        self.assertNotIn("scale", v.verdict_b2_reason)

    def test_face_scale_single_jitter_frames_not_flagged(self):
        fr = self._frames()
        fr[5].face_wh = (150.0, 180.0); fr[6].face_wh = (150.0, 180.0)  # 2 frames only
        v = verdict_from_step_frames(fr, expected_identity="alice", matrices=_gallery())
        self.assertNotIn("scale", v.verdict_plus_reason)

    def test_face_scale_within_limit_not_flagged(self):
        fr = self._frames()
        for f in fr[5:]:
            f.face_wh = (107.0, 126.0)  # 1.07x: max accepted genuine
        v = verdict_from_step_frames(fr, expected_identity="alice", matrices=_gallery())
        self.assertNotIn("scale", v.verdict_plus_reason)

    def _tracker(self, direction=HeadDirection.LOOK_LEFT):
        t = [0.0]
        tr = C1OnlineVerdictTracker(direction=direction, expected_identity="alice",
                                    enrollment_index={"matrices": _gallery(alice=True, bob=True)},
                                    enrollments=None, shadow=True, step_timer_t0=0.0,
                                    clock=lambda: t[0])
        tr.set_baseline(_pose(0.0))
        return tr, t

    def test_tracker_scale_then_finalize_deny(self):
        from research_rule_sets import REASON_PLUS_FACE_SCALE
        tr, t = self._tracker()
        a = np.zeros(128); a[0] = 1.0
        for i, wh in enumerate([(100, 120)] * 3 + [(100, 120), (140, 170), (140, 170), (140, 170)]):
            t[0] = (i + 1) * 0.3
            tr.observe(phase="WAIT_MOVE", face_count=1, pose=_pose(0.14), embedding=a,
                       face_wh=wh)
        self.assertEqual(tr.plus_first_fail_reason, REASON_PLUS_FACE_SCALE)
        v = tr.finalize_with_session(gesture_ok=True, fail_reason="NONE")
        self.assertEqual(v.verdict_b2, VERDICT_ACCEPT)
        self.assertEqual(v.verdict_plus, VERDICT_DENY)
        self.assertIn(REASON_PLUS_FACE_SCALE, v.verdict_plus_reason)

    def test_wrong_direction_tracked_even_when_face_check_fails(self):
        tr, t = self._tracker(direction=HeadDirection.LOOK_RIGHT)
        bob = np.zeros(128); bob[1] = 1.0
        for i, yaw in enumerate([0.0, 0.3, 0.6]):  # turning LEFT on a RIGHT challenge
            t[0] = (i + 1) * 0.3
            tr.observe(phase="WAIT_MOVE", face_count=1, pose=_pose(yaw), embedding=bob)
        self.assertEqual(tr.plus_first_fail_reason, "wrong_direction")

    def test_b2_post_c1_pad_spoof_denies(self) -> None:
        from research_thesis_rules import (
            REASON_B2_POST_C1_PAD_SPOOF,
            VERDICT_ACCEPT,
            VERDICT_DENY,
            b2_final_verdict_after_post_c1_pad,
        )

        v, r = b2_final_verdict_after_post_c1_pad(
            c1_b2_ok=True,
            c1_b2_reason="challenge1_b2_ok",
            pad_state="SPOOF",
            pad_median=0.12,
        )
        self.assertEqual((v, r), (VERDICT_DENY, REASON_B2_POST_C1_PAD_SPOOF))
        v2, _ = b2_final_verdict_after_post_c1_pad(
            c1_b2_ok=True,
            c1_b2_reason="challenge1_b2_ok",
            pad_state="REAL",
            pad_median=0.95,
        )
        self.assertEqual(v2, VERDICT_ACCEPT)

    def test_disable_t004_uses_one_frame(self) -> None:
        from research_thesis_rules import RULE_T004, plus_same_face_min_consecutive

        self.assertEqual(plus_same_face_min_consecutive(frozenset()), 2)
        self.assertEqual(plus_same_face_min_consecutive(frozenset({RULE_T004})), 1)

    def test_tracker_plus_abort_needs_two_consecutive(self):
        tr, t = self._tracker()
        a = np.zeros(128); a[0] = 1.0
        bob = np.zeros(128); bob[1] = 1.0
        out = []
        for i, e in enumerate([a, bob, a, bob, bob]):
            t[0] = (i + 1) * 0.3
            out.append(tr.observe(phase="WAIT_MOVE", face_count=1, pose=_pose(0.14), embedding=e))
        self.assertIsNotNone(out[1][0]); self.assertIsNone(out[1][1])  # B2 1 frame, S2+ not
        self.assertIsNone(out[3][1])
        self.assertIn("plus_face_changed", out[4][1])


if __name__ == "__main__":
    unittest.main()
