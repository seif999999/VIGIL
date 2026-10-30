"""Unit tests for research SCRFD→FaceNet alignment preprocess."""

from __future__ import annotations

import unittest

import numpy as np

from research_facenet_scrfd_align import (
    FACENET_5PT_TMPL_160,
    align_bgr_scrfd_5pt,
    scrfd_landmarks_usable,
)


def _lm(*, yaw: float = 0.0, pitch: float = 0.4, iod: float = 80.0) -> np.ndarray:
    """Synthetic SCRFD-like landmarks (same convention as test_challenge1)."""
    eye_y = 100.0
    left_eye = np.array([100.0, eye_y])
    right_eye = np.array([100.0 + iod, eye_y])
    eye_mid = (left_eye + right_eye) * 0.5
    nose = np.array(
        [
            eye_mid[0] + yaw * iod,
            eye_y + pitch * iod * 0.5,
        ]
    )
    left_mouth = np.array([eye_mid[0] - 0.35 * iod, eye_y + 0.9 * iod * 0.5])
    right_mouth = np.array([eye_mid[0] + 0.35 * iod, eye_y + 0.9 * iod * 0.5])
    return np.stack([left_eye, right_eye, nose, left_mouth, right_mouth])


class TestScrfdLandmarkGate(unittest.TestCase):
    def test_frontal_usable(self) -> None:
        ok, reason, yaw, _p, iod = scrfd_landmarks_usable(_lm(yaw=0.05))
        self.assertTrue(ok, reason)
        self.assertIsNotNone(yaw)
        self.assertGreater(iod or 0.0, 10.0)

    def test_profile_yaw_rejected(self) -> None:
        # Matches post-R-reset windows #3/#4/#7 (|yaw| >> 0.55).
        ok, reason, yaw, _p, _i = scrfd_landmarks_usable(
            _lm(yaw=1.7), max_abs_yaw=0.55
        )
        self.assertFalse(ok)
        self.assertIn("extreme_yaw", reason)
        self.assertGreater(abs(yaw or 0.0), 0.55)

    def test_three_quarter_allowed(self) -> None:
        ok, reason, yaw, _p, _i = scrfd_landmarks_usable(
            _lm(yaw=0.35), max_abs_yaw=0.55
        )
        self.assertTrue(ok, reason)
        self.assertGreater(abs(yaw or 0.0), 0.2)


class TestAlignWarp(unittest.TestCase):
    def test_align_produces_160_batch(self) -> None:
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Draw a bright face-ish blob so warp is not blank.
        cv_lm = _lm(yaw=0.0)
        for x, y in cv_lm.astype(int):
            img[max(0, y - 8) : y + 8, max(0, x - 8) : x + 8] = (200, 180, 160)
        res = align_bgr_scrfd_5pt(img, cv_lm)
        self.assertTrue(res.usable, res.reason)
        assert res.aligned_bgr is not None and res.batch is not None
        self.assertEqual(res.aligned_bgr.shape, (160, 160, 3))
        self.assertEqual(res.batch.shape, (1, 160, 160, 3))
        self.assertLessEqual(float(res.batch.max()), 1.0 + 1e-5)
        self.assertEqual(FACENET_5PT_TMPL_160.shape, (5, 2))

    def test_extreme_yaw_no_batch(self) -> None:
        img = np.full((480, 640, 3), 80, dtype=np.uint8)
        res = align_bgr_scrfd_5pt(img, _lm(yaw=2.0), max_abs_yaw=0.55)
        self.assertFalse(res.usable)
        self.assertEqual(res.status, "extreme_yaw")
        self.assertIsNone(res.batch)


if __name__ == "__main__":
    unittest.main()
