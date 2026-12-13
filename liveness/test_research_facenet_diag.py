"""Research FaceNet collapsed-embed diagnostics (no camera)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from facenet_identity import (
    DEFAULT_ENROLLMENT_PATH,
    MATCH_THRESHOLD,
    build_enrollment_index,
    load_enrollments,
    match_identity,
)
from research_facenet_diag import (
    crop_content_sha256_12,
    gallery_low_norm_indices,
    nearest_gallery_hit,
    save_diag_capture,
    suspect_collapsed_embed,
)


class GalleryLowNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = Path(DEFAULT_ENROLLMENT_PATH)
        if not path.is_file():
            raise unittest.SkipTest("enrollments.json missing")
        cls.db = load_enrollments(path)
        cls.idx = build_enrollment_index(cls.db)
        ids = list((cls.db.get("identities") or {}).keys())
        if not ids:
            raise unittest.SkipTest("no enrolled identities")
        cls.ident = ids[0]
        cls.mat = cls.idx["matrices"][cls.ident]

    def test_gallery_contains_low_norm_rows(self) -> None:
        low = gallery_low_norm_indices(self.idx, identity_id=self.ident, norm_max=6.0)
        self.assertGreaterEqual(len(low), 1)
        # Index 22 in current Seif gallery is the lowest (~4.13)
        norms = {i: n for i, n in low}
        self.assertTrue(any(n < 4.5 for n in norms.values()))

    def test_blank_like_query_matches_low_norm_gallery_under_thr9(self) -> None:
        """CONFIRMED defect class: near-collapsed query MATCH under thr 9.0.

        Physical window #4: emb_norm~4.1–4.5, L2~1.9 → ACCEPT.
        Blank DeepFace fallback: emb_norm~3.7, L2~1.96 to gallery[22].
        Here we simulate with a scaled low-norm gallery vector (no DeepFace).
        """
        low = gallery_low_norm_indices(self.idx, identity_id=self.ident, norm_max=6.0)
        gi, gnorm = min(low, key=lambda t: t[1])
        # Query in the same basin as the low-norm enrolled vector.
        q = (self.mat[gi] * 0.92).tolist()
        qn = float(np.linalg.norm(q))
        self.assertLess(qn, 6.0)
        m = match_identity(q, self.db, threshold=MATCH_THRESHOLD, enrollment_index=self.idx)
        hit = nearest_gallery_hit(q, self.idx)
        self.assertTrue(m.recognized)
        self.assertLess(m.best_distance or 99.0, 5.0)
        self.assertEqual(hit.gallery_index, gi)
        self.assertLess(hit.gallery_norm or 99.0, 6.0)
        # Research floor 2.0 would NOT reject this (window #4 still accepted).
        from live_research_e2e_auth import RESEARCH_MIN_QUERY_EMBED_NORM

        self.assertGreaterEqual(qn, RESEARCH_MIN_QUERY_EMBED_NORM)

    def test_healthy_impostor_like_norm_does_not_flag_collapse(self) -> None:
        # Typical DENY windows: emb_norm ~13, L2 ~12
        self.assertFalse(
            suspect_collapsed_embed(
                embed_norm=13.3, l2=11.8, gallery_norm=11.7, opencv_confidence=0.9, opencv_has_eyes=True
            )
        )

    def test_window4_pattern_flags_suspect(self) -> None:
        self.assertTrue(
            suspect_collapsed_embed(
                embed_norm=4.42,
                l2=1.91,
                gallery_norm=4.13,
                opencv_confidence=0.0,
                opencv_has_eyes=False,
            )
        )

    def test_crop_hash_stable_and_capture_writes_files(self) -> None:
        crop = np.zeros((40, 40, 3), dtype=np.uint8)
        h1 = crop_content_sha256_12(crop)
        h2 = crop_content_sha256_12(crop)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 12)
        with tempfile.TemporaryDirectory() as td:
            paths = save_diag_capture(
                Path(td),
                frame_bgr=np.zeros((80, 80, 3), dtype=np.uint8),
                crop_bgr=crop,
                meta={"frame_seq": 1, "note": "unit"},
                stem="unit_test",
            )
            names = {p.name for p in paths}
            self.assertIn("unit_test_frame.jpg", names)
            self.assertIn("unit_test_crop.jpg", names)
            self.assertIn("unit_test_meta.json", names)


class MedianLogWindow4ReproduceTests(unittest.TestCase):
    def test_median_cannot_stop_all_frames_collapsed(self) -> None:
        from research_e2e_decision import (
            IDENTITY_AGG_MEDIAN,
            IdentityState,
            summarize_identity,
            route_after_pad_window,
            E2EDecision,
        )

        # 21 evals all matching like window #4
        distances = [(1.91, "Seif")] * 21
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.MATCH)
        self.assertAlmostEqual(idn.decision_distance or 0.0, 1.91, places=2)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.ACCEPT)


class DeepFaceFallbackProbeTests(unittest.TestCase):
    """Requires auth venv (deepface + onnx). Skips otherwise."""

    def test_blank_crop_opencv_fallback_matches_gallery22(self) -> None:
        try:
            from deepface.modules import detection  # noqa: F401
            from facenet_identity import FaceNetIdentity
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"deepface/facenet unavailable: {exc}")

        path = Path(DEFAULT_ENROLLMENT_PATH)
        if not path.is_file():
            self.skipTest("enrollments missing")
        db = load_enrollments(path)
        idx = build_enrollment_index(db)
        fn = FaceNetIdentity(backend="onnx")
        try:
            fn.warm_up()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"FaceNet warm_up failed: {exc}")

        blank = np.zeros((160, 160, 3), dtype=np.uint8)
        from research_facenet_diag import opencv_extract_diag

        ocv = opencv_extract_diag(blank)
        self.assertEqual(ocv.get("confidence"), 0.0)
        self.assertFalse(ocv.get("has_eyes"))
        emb, _ms, err = fn.embed_bgr(blank, enforce_detection=False)
        self.assertIsNone(err)
        assert emb is not None
        qn = float(np.linalg.norm(emb))
        m = match_identity(emb, db, enrollment_index=idx)
        hit = nearest_gallery_hit(emb, idx)
        self.assertLess(qn, 5.0)
        self.assertTrue(m.recognized)
        self.assertLess(m.best_distance or 99.0, 3.0)
        self.assertEqual(hit.gallery_index, 22)
        self.assertTrue(
            suspect_collapsed_embed(
                embed_norm=qn,
                l2=m.best_distance,
                gallery_norm=hit.gallery_norm,
                opencv_confidence=ocv.get("confidence"),
                opencv_has_eyes=ocv.get("has_eyes"),
            )
        )


if __name__ == "__main__":
    unittest.main()
