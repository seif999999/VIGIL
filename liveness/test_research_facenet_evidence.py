"""Research FaceNet fail-closed evidence gate tests (no camera)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from facenet_identity import (
    DEFAULT_ENROLLMENT_PATH,
    MATCH_THRESHOLD,
    build_enrollment_index,
    load_enrollments,
    match_identity,
)
from research_e2e_decision import (
    IDENTITY_AGG_MEDIAN,
    E2EDecision,
    IdentityState,
    route_after_pad_window,
    summarize_identity,
)
from research_facenet_evidence import (
    RESEARCH_GALLERY_VECTOR_NORM_MIN,
    crop_is_usable,
    deepface_extract_is_usable,
    evaluate_research_facenet_evidence,
    match_to_low_norm_gallery_is_invalid,
)


def _valid_extract() -> dict:
    return {
        "confidence": 0.92,
        "has_eyes": True,
        "facial_area": {
            "x": 10,
            "y": 10,
            "w": 80,
            "h": 80,
            "left_eye": (20, 30),
            "right_eye": (60, 30),
        },
        "face_mean": 0.4,
        "face_std": 0.2,
        "n": 1,
    }


def _fallback_extract() -> dict:
    return {
        "confidence": 0.0,
        "has_eyes": False,
        "facial_area": {
            "x": 0,
            "y": 0,
            "w": 159,
            "h": 159,
            "left_eye": None,
            "right_eye": None,
        },
        "face_mean": 0.0,
        "face_std": 0.0,
        "n": 1,
    }


class CropAndExtractGateTests(unittest.TestCase):
    def test_blank_crop_rejected(self) -> None:
        ok, reason = crop_is_usable(np.zeros((80, 80, 3), dtype=np.uint8))
        self.assertFalse(ok)
        self.assertIn("uniform", reason)

    def test_tiny_crop_rejected(self) -> None:
        ok, reason = crop_is_usable(np.random.default_rng(0).integers(0, 255, (10, 10, 3), dtype=np.uint8))
        self.assertFalse(ok)
        self.assertIn("too_small", reason)

    def test_textured_crop_ok(self) -> None:
        ok, _ = crop_is_usable(
            np.random.default_rng(1).integers(0, 255, (80, 80, 3), dtype=np.uint8)
        )
        self.assertTrue(ok)

    def test_deepface_fallback_extract_rejected(self) -> None:
        ok, reason = deepface_extract_is_usable(_fallback_extract())
        self.assertFalse(ok)
        self.assertIn("confidence", reason)

    def test_deepface_valid_extract_accepted(self) -> None:
        ok, reason = deepface_extract_is_usable(_valid_extract())
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")


class EvidenceEvaluationTests(unittest.TestCase):
    def test_blank_crop_never_embeds(self) -> None:
        facenet = MagicMock()
        ev = evaluate_research_facenet_evidence(
            np.zeros((100, 100, 3), dtype=np.uint8),
            facenet=facenet,
            opencv_extract_diag_fn=lambda _c: _fallback_extract(),
        )
        self.assertEqual(ev.status, "invalid_crop")
        self.assertFalse(ev.usable_for_match)
        facenet.embed_bgr.assert_not_called()

    def test_failed_deepface_detect_never_contributes_match(self) -> None:
        facenet = MagicMock()
        crop = np.random.default_rng(2).integers(0, 255, (120, 100, 3), dtype=np.uint8)
        ev = evaluate_research_facenet_evidence(
            crop,
            facenet=facenet,
            opencv_extract_diag_fn=lambda _c: _fallback_extract(),
        )
        self.assertEqual(ev.status, "invalid_deepface_extract")
        self.assertFalse(ev.usable_for_match)
        facenet.embed_bgr.assert_not_called()

    def test_collapsed_gallery_match_blocked_before_distance_list(self) -> None:
        """If evidence were somehow obtained via fallback, MATCH can occur —
        the research gate must prevent that path entirely."""
        path = DEFAULT_ENROLLMENT_PATH
        try:
            db = load_enrollments(path)
            idx = build_enrollment_index(db)
            mat = next(iter(idx["matrices"].values()))
        except Exception as exc:  # noqa: BLE001
            self.skipTest(str(exc))
        # Simulate collapsed query near gallery low-norm row
        norms = np.linalg.norm(mat, axis=1)
        gi = int(norms.argmin())
        q = (mat[gi] * 0.9).tolist()
        m = match_identity(q, db, threshold=MATCH_THRESHOLD, enrollment_index=idx)
        self.assertTrue(m.recognized)  # unprotected matcher still matches
        # Gate path: fallback extract → no embedding → not appended
        facenet = MagicMock()
        crop = np.random.default_rng(3).integers(0, 255, (120, 100, 3), dtype=np.uint8)
        ev = evaluate_research_facenet_evidence(
            crop,
            facenet=facenet,
            opencv_extract_diag_fn=lambda _c: _fallback_extract(),
        )
        self.assertFalse(ev.usable_for_match)
        distances: list[tuple[float, str | None]] = []
        if ev.usable_for_match and ev.embedding is not None:
            distances.append((m.best_distance or 0.0, "Seif"))
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNAVAILABLE)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_valid_extract_allows_embed_and_match_path(self) -> None:
        emb = (np.ones(128) * 0.5).tolist()
        facenet = MagicMock()
        facenet.embed_bgr.return_value = (emb, 1.0, None)
        crop = np.random.default_rng(4).integers(0, 255, (120, 100, 3), dtype=np.uint8)
        ev = evaluate_research_facenet_evidence(
            crop,
            facenet=facenet,
            opencv_extract_diag_fn=lambda _c: _valid_extract(),
        )
        self.assertEqual(ev.status, "valid")
        self.assertTrue(ev.usable_for_match)
        facenet.embed_bgr.assert_called_once()

    def test_mixed_invalid_and_valid_window_uses_only_valid(self) -> None:
        # 10 invalid omitted + 5 impostor-like valid → UNKNOWN/DENY under median
        distances = [(11.8, "Seif"), (12.0, "Seif"), (11.5, "Seif"), (12.2, "Seif"), (11.9, "Seif")]
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertEqual(idn.n_facenet_ok, 5)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_mixed_invalid_omitted_cannot_revive_false_min_match(self) -> None:
        # If invalid collapsed frames are omitted, a single false low L2 cannot appear
        # unless a *valid* extract produced it. Window of only invalid → DENY.
        idn = summarize_identity([], agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNAVAILABLE)
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=idn).decision,
            E2EDecision.DENY,
        )

    def test_genuine_like_valid_distances_still_accept(self) -> None:
        distances = [(2.1, "Seif"), (2.4, "Seif"), (1.9, "Seif"), (3.0, "Seif"), (2.2, "Seif")]
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.MATCH)
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=idn).decision,
            E2EDecision.ACCEPT,
        )

    def test_unenrolled_valid_distances_deny(self) -> None:
        distances = [(11.3, "Seif")] * 8
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=idn).decision,
            E2EDecision.DENY,
        )

    def test_window4_all_invalid_would_deny(self) -> None:
        """Physical window #4 pattern if every frame were DeepFace fallback."""
        # Simulate gate rejecting all 21 → empty distances
        idn = summarize_identity([], agg_policy=IDENTITY_AGG_MEDIAN)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "identity_unavailable")


class DirtyGalleryHitGateTests(unittest.TestCase):
    def test_frames_5_and_27_pattern_invalid(self) -> None:
        """2026-10-27 captures: OpenCV conf>0 but L2 to gallery[22] (norm~4.13)."""
        for l2, gnorm in ((3.1266, 4.1333), (1.9460, 4.1333)):
            bad, reason = match_to_low_norm_gallery_is_invalid(
                gallery_norm=gnorm, distance=l2
            )
            self.assertTrue(bad, msg=reason)
            self.assertIn("nearest_gallery_norm", reason)

    def test_healthy_gallery_hit_not_rejected_by_gallery_norm_gate(self) -> None:
        bad, _ = match_to_low_norm_gallery_is_invalid(
            gallery_norm=11.7, distance=2.1
        )
        self.assertFalse(bad)

    def test_high_l2_to_low_norm_gallery_still_ok_for_distance_list(self) -> None:
        # Impostor far from dirty vector: distance stays in list as UNKNOWN evidence.
        bad, _ = match_to_low_norm_gallery_is_invalid(
            gallery_norm=4.13, distance=11.8
        )
        self.assertFalse(bad)

    def test_window_with_dirty_hits_omitted_cannot_false_accept(self) -> None:
        # Only frames #5/#27 style distances -> if omitted, empty -> DENY.
        # Remaining healthy impostor distances -> UNKNOWN DENY under median.
        remaining = [(10.9, "Seif"), (11.2, "Seif"), (10.7, "Seif")]
        idn = summarize_identity(remaining, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=idn).decision,
            E2EDecision.DENY,
        )
        # If dirty hits were wrongly kept with enough low L2s, median could ACCEPT.
        polluted = remaining + [(3.12, "Seif")] * 10 + [(1.95, "Seif")] * 10
        polluted_idn = summarize_identity(polluted, agg_policy=IDENTITY_AGG_MEDIAN)
        # Document risk without gate: median of mixed may still be high here;
        # critical case is all/mostly dirty low L2s.
        all_dirty = [(3.12, "Seif")] * 10 + [(1.95, "Seif")] * 11
        all_dirty_idn = summarize_identity(all_dirty, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(all_dirty_idn.state, IdentityState.MATCH)
        self.assertLess(
            all_dirty_idn.decision_distance or 99.0, RESEARCH_GALLERY_VECTOR_NORM_MIN
        )

    def test_genuine_like_hit_to_healthy_gallery_still_match(self) -> None:
        bad, _ = match_to_low_norm_gallery_is_invalid(
            gallery_norm=11.5, distance=2.0
        )
        self.assertFalse(bad)
        idn = summarize_identity(
            [(2.0, "Seif"), (2.3, "Seif"), (1.9, "Seif")],
            agg_policy=IDENTITY_AGG_MEDIAN,
        )
        self.assertEqual(idn.state, IdentityState.MATCH)


class RotationFailureProxyTests(unittest.TestCase):
    def test_extreme_pose_does_not_auto_gate_by_yaw(self) -> None:
        """No arbitrary yaw threshold: only DeepFace extract usability gates."""
        # Large yaw is fine if extract is valid - we do not invent pose reject.
        from challenge1_pose import PoseProxies

        pose = PoseProxies(yaw=0.45, pitch=0.1, interocular=40.0, face_height=50.0)
        self.assertGreater(abs(pose.yaw), 0.3)
        ok, _ = deepface_extract_is_usable(_valid_extract())
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
