"""Tests for opt-in live enrollment (synthetic frames / mocked PAD)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from facenet_identity import empty_enrollment_db, load_enrollments, save_enrollments
from fasnet_liveness import FasNetClass, FasNetResult
from live_enrollment import (
    LIVE_ENROLL_TARGET_COUNT,
    LiveEnrollmentCapture,
    clear_all_live,
    clear_live_identity,
    frame_pad_state_real,
    merge_enrollment_galleries,
    resolve_enroll_name,
    run_live_enroll_loop,
    save_live_identity_embeddings,
)
from live_runtime import InterruptFlag


def _fake_det(*, face_count: int = 1, decision: str = "FACE_OK"):
    face = SimpleNamespace(
        x1=10,
        y1=10,
        x2=110,
        y2=110,
        bbox=(10, 10, 110, 110),
        landmarks=np.array(
            [[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], dtype=np.float32
        ),
    )
    return SimpleNamespace(
        face_count=face_count,
        decision=SimpleNamespace(value=decision),
        faces=[face] if face_count >= 1 else [],
    )


def _real_fas(real_mass: float = 0.97) -> FasNetResult:
    return FasNetResult(
        is_real=True,
        antispoof_score=real_mass,
        predicted_class=FasNetClass.REAL,
        inference_ms=1.0,
        facial_area_xywh=(0, 0, 80, 80),
        real_score_avg=real_mass,
        spoof_score_combined=1.0 - real_mass,
    )


def _spoof_fas() -> FasNetResult:
    return FasNetResult(
        is_real=False,
        antispoof_score=0.92,
        predicted_class=FasNetClass.SPOOF,
        inference_ms=1.0,
        facial_area_xywh=(0, 0, 80, 80),
        real_score_avg=0.2,
        spoof_score_combined=0.92,
    )


class PadGateTests(unittest.TestCase):
    def test_spoof_rejected(self) -> None:
        ok, reason = frame_pad_state_real(
            face_decision="FACE_OK", fas=_spoof_fas()
        )
        self.assertFalse(ok)
        self.assertIn("pad", reason)

    def test_real_accepted(self) -> None:
        ok, _ = frame_pad_state_real(face_decision="FACE_OK", fas=_real_fas())
        self.assertTrue(ok)


class LiveCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        self.onnx = MagicMock()

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_two_faces_rejected(self, mock_embed: MagicMock) -> None:
        cap = LiveEnrollmentCapture(identity="Alice", target_count=1)
        det = _fake_det(face_count=2, decision="MULTIPLE_FACES")
        added = cap.try_add_frame(
            self.frame, det=det, fas=_real_fas(), onnx_fwd=self.onnx
        )
        self.assertFalse(added)
        mock_embed.assert_not_called()

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_spoof_pad_rejected(self, mock_embed: MagicMock) -> None:
        cap = LiveEnrollmentCapture(identity="Alice", target_count=1)
        det = _fake_det()
        added = cap.try_add_frame(
            self.frame, det=det, fas=_spoof_fas(), onnx_fwd=self.onnx
        )
        self.assertFalse(added)
        mock_embed.assert_not_called()

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_low_norm_rejected(self, mock_embed: MagicMock) -> None:
        tiny = [0.001] * 128
        mock_embed.return_value = (tiny, SimpleNamespace(aligned_bgr=self.frame), 1.0, None)
        cap = LiveEnrollmentCapture(identity="Alice", target_count=1)
        det = _fake_det()
        self.assertFalse(
            cap.try_add_frame(
                self.frame, det=det, fas=_real_fas(), onnx_fwd=self.onnx
            )
        )
        self.assertIn("low_norm", cap.last_reject)

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_duplicate_frame_rejected(self, mock_embed: MagicMock) -> None:
        emb = np.random.randn(128).astype(np.float64)
        emb = (emb / np.linalg.norm(emb) * 8.0).tolist()
        mock_embed.return_value = (emb, SimpleNamespace(aligned_bgr=self.frame), 1.0, None)
        cap = LiveEnrollmentCapture(identity="Alice", target_count=2)
        det = _fake_det()
        self.assertTrue(
            cap.try_add_frame(
                self.frame, det=det, fas=_real_fas(), onnx_fwd=self.onnx
            )
        )
        self.assertFalse(
            cap.try_add_frame(
                self.frame, det=det, fas=_real_fas(), onnx_fwd=self.onnx
            )
        )
        self.assertEqual(cap.last_reject, "duplicate_frame")

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_partial_not_saved(self, mock_embed: MagicMock) -> None:
        emb = np.random.randn(128).astype(np.float64)
        emb = (emb / np.linalg.norm(emb) * 8.0).tolist()
        mock_embed.return_value = (emb, SimpleNamespace(aligned_bgr=self.frame), 1.0, None)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "live.json"
            with self.assertRaises(ValueError):
                save_live_identity_embeddings("Bob", [emb], path=path)

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_success_writes_live_only(self, mock_embed: MagicMock) -> None:
        base_dir = tempfile.mkdtemp()
        self.addCleanup(lambda: None)
        td = Path(base_dir)
        base_path = td / "base.json"
        live_path = td / "live.json"
        base_db = empty_enrollment_db()
        base_db["identities"]["Seif"] = {
            "display_name": "Seif",
            "embeddings": [[0.1] * 128],
            "source_images": [],
            "image_fingerprints": [],
        }
        save_enrollments(base_db, base_path)
        before = base_path.read_bytes()

        emb = np.random.randn(128).astype(np.float64)
        emb = (emb / np.linalg.norm(emb) * 8.0).tolist()

        def _embed_side_effect(frame, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            return e, SimpleNamespace(aligned_bgr=frame.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect
        cap = LiveEnrollmentCapture(
            identity="NewPerson",
            target_count=LIVE_ENROLL_TARGET_COUNT,
        )
        det = _fake_det()
        for i in range(LIVE_ENROLL_TARGET_COUNT):
            f = np.full_like(self.frame, i, dtype=np.uint8)
            cap.try_add_frame(f, det=det, fas=_real_fas(), onnx_fwd=self.onnx)
        self.assertTrue(cap.finish_ok())
        save_live_identity_embeddings("NewPerson", cap.embeddings, path=live_path)
        self.assertEqual(base_path.read_bytes(), before)
        live_db = load_enrollments(live_path)
        self.assertEqual(
            len(live_db["identities"]["NewPerson"]["embeddings"]),
            LIVE_ENROLL_TARGET_COUNT,
        )
        self.assertEqual(live_db["identities"]["NewPerson"]["source_images"], [])


class MergeClearTests(unittest.TestCase):
    def test_merge_in_memory(self) -> None:
        base = empty_enrollment_db()
        base["identities"]["A"] = {
            "display_name": "A",
            "embeddings": [[1.0] * 128],
            "source_images": [],
            "image_fingerprints": [],
        }
        live = empty_enrollment_db()
        live["identities"]["B"] = {
            "display_name": "B",
            "embeddings": [[2.0] * 128],
            "source_images": [],
            "image_fingerprints": [],
        }
        merged = merge_enrollment_galleries(base, live)
        self.assertIn("A", merged["identities"])
        self.assertIn("B", merged["identities"])
        self.assertNotIn("B", base["identities"])

    def test_clear(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "live.json"
            db = empty_enrollment_db()
            db["identities"]["X"] = {
                "display_name": "X",
                "embeddings": [[0.2] * 128],
                "source_images": [],
                "image_fingerprints": [],
            }
            save_enrollments(db, path)
            self.assertTrue(clear_live_identity("X", path=path))
            self.assertFalse(path.is_file())
            save_enrollments(db, path)
            clear_all_live(path=path)
            self.assertFalse(path.is_file())

    def test_resolve_duplicate_name(self) -> None:
        self.assertIsNone(
            resolve_enroll_name("Seif", {"Seif"}, prompt_fn=lambda _: "ignored")
        )
        self.assertIsNone(resolve_enroll_name("", set(), prompt_fn=lambda _: ""))


class RunnerInterruptCheckTests(unittest.TestCase):
    """Same interrupt_check contract as live_research_e2e_auth._try_live_enroll_key."""

    def test_bool_interrupt_check_raises_type_error(self) -> None:
        interrupt = InterruptFlag()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cap = MagicMock()
        cap.read.return_value = (True, frame)
        detector = MagicMock()
        detector.detect.return_value = _fake_det(face_count=0, decision="NO_FACE")
        fasnet = MagicMock()
        facenet = MagicMock()
        with self.assertRaises(TypeError):
            run_live_enroll_loop(
                cap=cap,
                window="test",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=Path("unused.json"),
                poll_key=lambda _ms: 27,
                interrupt_check=interrupt.is_set,
                min_interval_s=0.0,
            )

    def test_runner_style_lambda_exits_cleanly(self) -> None:
        interrupt = InterruptFlag()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cap = MagicMock()
        cap.read.return_value = (True, frame)
        detector = MagicMock()
        detector.detect.return_value = _fake_det(face_count=0, decision="NO_FACE")
        fasnet = MagicMock()
        facenet = MagicMock()
        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="test",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=live_path,
                poll_key=lambda _ms: 27,
                interrupt_check=lambda: interrupt.is_set,
                min_interval_s=0.0,
            )
        self.assertFalse(ok)
        self.assertIn("aborted", msg)


class TelemetryHoldTests(unittest.TestCase):
    def test_hold_blocks_finish(self) -> None:
        from attempt_telemetry import AttemptTelemetry

        sender = MagicMock()
        tele = AttemptTelemetry(sender=sender, logger=None)
        tele.start(SimpleNamespace(attempt_id="t"))
        sender.emit.reset_mock()
        tele.hold_events()
        attempt = SimpleNamespace(
            last_decision=SimpleNamespace(value="ACCEPT"),
            last_reason="ok",
            identity=None,
            pad_state="",
            attempt_id="t",
        )
        tele.ensure_finished(attempt)
        sender.emit.assert_not_called()
        tele.release_events()


if __name__ == "__main__":
    unittest.main()
