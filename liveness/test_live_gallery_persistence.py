"""Live enrollment gallery persistence (synthetic embeddings only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from unittest.mock import MagicMock, patch

import numpy as np

from facenet_identity import MATCH_THRESHOLD, build_enrollment_index, match_identity
from live_enrollment import (
    LIVE_ENROLL_TARGET_COUNT,
    empty_enrollment_db,
    load_live_enrollments,
    save_live_identity_embeddings,
)
from live_runtime import InterruptFlag


def _synthetic_embedding_pack(seed: int = 0) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(128)
    base = base / np.linalg.norm(base) * 8.0
    out: list[list[float]] = []
    for i in range(LIVE_ENROLL_TARGET_COUNT):
        e = base + rng.standard_normal(128) * (0.02 + i * 0.001)
        e = e / np.linalg.norm(e) * 8.0
        out.append(e.astype(np.float64).tolist())
    return out


class LiveGalleryPersistenceTests(unittest.TestCase):
    def test_enroll_reload_new_session_matches_user_1(self) -> None:
        embeds = _synthetic_embedding_pack(42)
        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "enrollments_live.json"
            save_live_identity_embeddings("user_1", embeds, path=live_path)
            self.assertTrue(live_path.is_file())

            db = load_live_enrollments(live_path)
            index = build_enrollment_index(db)
            query = embeds[0]
            m = match_identity(
                query,
                db,
                threshold=MATCH_THRESHOLD,
                enrollment_index=index,
            )
            self.assertTrue(m.recognized, m)
            self.assertEqual(m.identity, "user_1")

            db2 = load_live_enrollments(live_path)
            index2 = build_enrollment_index(db2)
            m2 = match_identity(
                embeds[7],
                db2,
                threshold=MATCH_THRESHOLD,
                enrollment_index=index2,
            )
            self.assertTrue(m2.recognized)
            self.assertEqual(m2.identity, "user_1")


class EmptyLiveGalleryStartupTests(unittest.TestCase):
    def test_run_session_empty_gallery_returns_zero(self) -> None:
        import live_research_e2e_auth as mod
        from types import SimpleNamespace

        interrupt = InterruptFlag()

        class _StubDisplayLoop:
            def __init__(self, **kwargs):
                pass

            def start(self) -> None:
                return None

            def stop(self) -> None:
                return None

            def suspend(self) -> None:
                return None

            def resume(self) -> None:
                return None

            def publish(self, snap) -> None:
                return None

        fake_cap = MagicMock()
        reads = {"n": 0}

        def read_side_effect():
            reads["n"] += 1
            if reads["n"] >= 3:
                interrupt.set()
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        fake_cap.read.side_effect = read_side_effect
        pipeline = MagicMock()
        pipeline.enrollments = empty_enrollment_db()
        pipeline.enrollment_index = build_enrollment_index(empty_enrollment_db())
        pipeline.warm_up.return_value = {"fasnet_init_ms": 1.0, "facenet_init_ms": 1.0}
        args = SimpleNamespace(
            enrollment_db=Path("data/enrollments.json"),
            live_enrollments_path=None,
            camera=0,
            min_interval_ms=1000.0,
            no_tts=True,
            mode="challenge",
            profile=False,
            webots_host=None,
            webots_port=5020,
            webots_preview=False,
            webots_preview_port=5021,
            facenet_preprocess="scrfd_align",
            facenet_window_agg="median",
            live_enroll=False,
            ignore_base_gallery=False,
            enroll_name="",
            enroll_debug=False,
            attempt_log_dir=None,
            label="",
            c1_steps=1,
            c1_timeout_ms=18000.0,
            c1_baseline_ms=700.0,
            c1_hold_ms=400.0,
            c1_post_speech_pause_s=0.0,
            c1_step_pause_s=2.5,
            c1_recenter_between_steps=False,
            post_c1_recenter_timeout_s=8.0,
            post_c1_recenter_hold_s=0.5,
            post_c1_recenter_max_abs_yaw=0.35,
            no_post_c1_recenter=False,
            facenet_diag_opencv=False,
            facenet_diag_capture_dir=None,
            facenet_diag_capture_mode="suspect",
        )
        with (
            patch.object(mod, "create_scrfd_detector", return_value=MagicMock()),
            patch.object(mod, "FriendAuthPipeline", return_value=pipeline),
            patch.object(mod, "load_live_enrollments", return_value=empty_enrollment_db()),
            patch.object(mod, "identity_embedding_count", return_value=0),
            patch.object(mod, "_open_camera", return_value=fake_cap),
            patch.object(mod, "prewarm_tts"),
            patch.object(mod.cv2, "namedWindow"),
            patch.object(mod.cv2, "imshow"),
            patch.object(mod.cv2, "destroyAllWindows"),
            patch.object(mod, "poll_key_code", return_value=-1),
            patch.object(mod, "preview_window_closed", return_value=False),
            patch.object(mod, "frame_is_usable", return_value=True),
            patch.object(mod, "ResearchDisplayLoop", _StubDisplayLoop),
        ):
            args.pad_backend = 'fasnet'  # legacy fake-model runner path
            code = mod.run_session(args, interrupt)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
