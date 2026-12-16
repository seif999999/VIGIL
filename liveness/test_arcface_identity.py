"""Unit tests for ArcFace identity backend (synthetic / mocked ONNX)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from arcface_identity import (
    ARC_MATCH_THRESHOLD,
    ARCFACE_INPUT_HW,
    EMBEDDING_DIM,
    ArcFaceIdentity,
    align_bgr_arcface_5pt,
    cosine_distance,
    l2_normalize,
    match_arcface_identity,
)
from identity_switch import (
    IdentityThresholds,
    build_identity_enrollment_index,
    match_identity_backend,
    normalize_identity_backend,
)


def _landmarks_frontal(h: int = 480, w: int = 640) -> list[list[float]]:
    cx, cy = w * 0.5, h * 0.42
    return [
        [cx - 40, cy - 10],
        [cx + 40, cy - 10],
        [cx, cy + 15],
        [cx - 25, cy + 45],
        [cx + 25, cy + 45],
    ]


class ArcFaceMathTests(unittest.TestCase):
    def test_cosine_distance_identical_zero(self) -> None:
        v = l2_normalize(np.arange(16, dtype=np.float64))
        self.assertAlmostEqual(cosine_distance(v, v), 0.0, places=6)

    def test_alignment_shape(self) -> None:
        img = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        aligned, reason, _y, _p, _i = align_bgr_arcface_5pt(img, _landmarks_frontal(240, 320))
        self.assertEqual(reason, "ok")
        assert aligned is not None
        self.assertEqual(aligned.shape[:2], ARCFACE_INPUT_HW)


class ArcFaceOnnxMockTests(unittest.TestCase):
    def test_embed_normalised_512(self) -> None:
        raw = np.random.randn(1, 512).astype(np.float32)
        session = MagicMock()
        session.get_inputs.return_value = [MagicMock(name="input.1")]
        session.run.return_value = [raw]
        model = ArcFaceIdentity()
        model._session = session
        model._input_name = "input.1"
        model._warmed = True
        img = np.zeros((112, 112, 3), dtype=np.uint8)
        blob = np.zeros((1, 3, 112, 112), dtype=np.float32)
        with patch("arcface_identity.aligned_bgr_to_nchw_blob", return_value=blob):
            emb, ms, err = model.embed_bgr_aligned(img)
        self.assertIsNone(err)
        assert emb is not None
        self.assertEqual(len(emb), EMBEDDING_DIM)
        n = float(np.linalg.norm(np.asarray(emb)))
        self.assertAlmostEqual(n, 1.0, places=4)


class IdentityBackendSwitchTests(unittest.TestCase):
    def test_default_backend_arcface(self) -> None:
        self.assertEqual(normalize_identity_backend(None), "arcface")

    def test_facenet_thresholds_unchanged(self) -> None:
        from facenet_identity import MATCH_THRESHOLD
        from research_e2e_decision import IDENTITY_CONFIDENT_MATCH_L2
        from research_rule_sets import SAME_FACE_L2_MAX

        th = IdentityThresholds.for_backend("facenet")
        self.assertEqual(th.match_threshold, MATCH_THRESHOLD)
        self.assertEqual(th.confident_match_max, IDENTITY_CONFIDENT_MATCH_L2)
        self.assertEqual(th.same_face_max, SAME_FACE_L2_MAX)

    def test_arcface_match_round_trip(self) -> None:
        v = l2_normalize(np.random.randn(EMBEDDING_DIM))
        db = {
            "identities": {
                "alice": {"display_name": "alice", "arcface_embeddings": [v.tolist()]},
            }
        }
        idx = build_identity_enrollment_index(db, "arcface")
        m = match_identity_backend(
            v.tolist(), db, backend="arcface", enrollment_index=idx
        )
        self.assertEqual(m.identity, "alice")
        self.assertIsNotNone(m.best_distance)
        self.assertLess(m.best_distance, ARC_MATCH_THRESHOLD)


class GalleryRoundTripTests(unittest.TestCase):
    def test_arcface_keys_preserve_facenet_and_voice(self) -> None:
        from live_enrollment import save_live_identity_embeddings, load_live_enrollments

        facenet = [([float(i)] * 128) for i in range(15)]
        arc = [l2_normalize(np.random.randn(512)).tolist() for _ in range(15)]
        voice = {
            "voice_centroid": l2_normalize(np.random.randn(256)).tolist(),
            "voice_valid_utterances": 5,
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "enrollments_live.json"
            save_live_identity_embeddings(
                "u1",
                facenet,
                path=path,
                arcface_embeddings=arc,
                voice_data=voice,
            )
            db = load_live_enrollments(path)
            rec = db["identities"]["u1"]
            self.assertEqual(len(rec["embeddings"]), 15)
            self.assertEqual(len(rec["arcface_embeddings"]), 15)
            self.assertIn("voice_centroid", rec)
            self.assertEqual(db.get("arcface_model"), "w600k_r50")


if __name__ == "__main__":
    unittest.main()