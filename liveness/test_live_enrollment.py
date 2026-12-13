"""Tests for opt-in live enrollment (synthetic frames / mocked PAD)."""

from __future__ import annotations

import tempfile
import time
import unittest
from functools import partial

import live_enrollment
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from facenet_identity import (
    MATCH_THRESHOLD,
    build_enrollment_index,
    empty_enrollment_db,
    load_enrollments,
    match_identity,
    save_enrollments,
)
from fasnet_liveness import FasNetClass, FasNetResult
from live_enrollment import (
    ENROLL_PHRASE_CENTER,
    ENROLL_PHRASE_START,
    ENROLL_PHRASE_TURN_LEFT,
    ENROLL_PHRASE_TURN_RIGHT,
    LIVE_ENROLL_TURN_COUNT_PER_SIDE,
    LIVE_ENROLL_MIN_SAMPLE_SPACING_S,
    LIVE_ENROLL_TARGET_COUNT,
    EnrollSpeechSequencer,
    LiveEnrollmentCapture,
    clear_all_live,
    clear_live_identity,
    enroll_success_line,
    face_too_small_for_enroll,
    frame_pad_state_real,
    merge_enrollment_galleries,
    next_auto_enroll_name,
    resolve_enroll_name,
    run_live_enroll_loop,
    save_live_identity_embeddings,
)
from research_e2e_perf import LatestFrameReader, read_fresh_frame as _read_fresh_frame
from live_runtime import InterruptFlag
from research_facenet_evidence import match_to_low_norm_gallery_is_invalid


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


class _PhaseDetector:
    """Fake detector: yaw follows the number of embeddings produced so far.

    n < target: frontal (yaw 0); next 5: left (yaw +0.25); then right (-0.25).
    Pass stay_frontal=True to keep yaw 0 forever (never turns).
    """

    def __init__(self, target: int, *, stay_frontal: bool = False) -> None:
        self.target = target
        self.stay_frontal = stay_frontal
        self.n = 0

    def detect(self, _frame):
        per = LIVE_ENROLL_TURN_COUNT_PER_SIDE
        nose_x = 50.0
        if not self.stay_frontal:
            if self.n >= self.target + per:
                nose_x = 40.0  # yaw -0.25
            elif self.n >= self.target:
                nose_x = 60.0  # yaw +0.25
        det = _fake_det()
        det.faces[0].landmarks = np.array(
            [[30, 40], [70, 40], [nose_x, 60], [35, 80], [65, 80]], dtype=np.float32
        )
        return det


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
    def test_same_image_embedding_guard(self, mock_embed: MagicMock) -> None:
        emb = np.random.randn(128).astype(np.float64)
        emb = (emb / np.linalg.norm(emb) * 8.0).tolist()
        mock_embed.return_value = (emb, SimpleNamespace(aligned_bgr=self.frame), 1.0, None)
        cap = LiveEnrollmentCapture(identity="Alice", target_count=2)
        det = _fake_det()
        t0 = 1000.0
        self.assertTrue(
            cap.try_add_frame(
                self.frame,
                det=det,
                fas=_real_fas(),
                onnx_fwd=self.onnx,
                now=t0,
            )
        )
        self.assertFalse(
            cap.try_add_frame(
                self.frame,
                det=det,
                fas=_real_fas(),
                onnx_fwd=self.onnx,
                now=t0 + LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05,
            )
        )
        self.assertIn("same_image", cap.last_reject)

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
            cap.try_add_frame(
                f,
                det=det,
                fas=_real_fas(),
                onnx_fwd=self.onnx,
                now=float(i) * (LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05),
            )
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

    def test_resolve_auto_user_name(self) -> None:
        self.assertEqual(resolve_enroll_name("", set()), "user_1")
        self.assertEqual(resolve_enroll_name("", {"user_1", "user_2"}), "user_3")

    def test_resolve_duplicate_name(self) -> None:
        self.assertIsNone(resolve_enroll_name("Seif", {"Seif"}))
        self.assertIsNone(resolve_enroll_name("user_1", {"user_1"}))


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

    @patch("cv2.namedWindow")
    @patch("cv2.imshow")
    def test_runner_style_lambda_exits_cleanly(self, _imshow, _named) -> None:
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
        tele.on_enroll_start(attempt, identity="user_1")
        self.assertTrue(sender.emit.called)
        sender.emit.reset_mock()
        tele.release_events()


class VoiceEnrollTests(unittest.TestCase):
    def setUp(self) -> None:
        patch("cv2.imshow").start()
        patch("cv2.namedWindow").start()

    def tearDown(self) -> None:
        patch.stopall()

    def test_speech_sequencer_no_overlap(self) -> None:
        t = [0.0]
        active_end = [0.0]

        def speak(text: str, *, blocking: bool = False) -> None:
            start = t[0]
            self.assertGreaterEqual(start, active_end[0] - 1e-9)
            end = start + 0.3
            active_end[0] = end
            t[0] = end

        seq = EnrollSpeechSequencer(speak_fn=speak)
        seq.say("one")
        seq.say("two")
        seq.flush()
        seq.shutdown(flush_first=False)
        self.assertEqual(seq.spoken, ["one", "two"])

    def test_face_too_small_uses_interocular(self) -> None:
        lm_small = np.array(
            [[50, 50], [52, 50], [51, 55], [49, 58], [53, 58]], dtype=np.float32
        )
        face = SimpleNamespace(landmarks=lm_small, bbox=(40, 40, 60, 60))
        det = SimpleNamespace(face_count=1, decision=SimpleNamespace(value="FACE_OK"), faces=[face])
        self.assertTrue(face_too_small_for_enroll(det))

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 3)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_continuous_collect_succeeds(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        pd = _PhaseDetector(3)

        def _embed_counted(frame_in, lm, onnx_fwd=None, **kwargs):
            pd.n += 1
            return _embed_side_effect(frame_in, lm, onnx_fwd=onnx_fwd, **kwargs)

        mock_embed.side_effect = _embed_counted
        spoken: list[str] = []
        t = [0.0]

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)
            t[0] += 0.2

        cap = MagicMock()
        n_reads = {"n": 0}

        def read_side_effect():
            n_reads["n"] += 1
            t[0] += 0.05
            if n_reads["n"] > 60:
                return False, None
            return True, np.full_like(frame, n_reads["n"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        detector = pd
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(live_enrollment, "append_enrollment_log",
                         side_effect=partial(live_enrollment.append_enrollment_log,
                                             path=Path(td) / "live_enroll_log.jsonl")),
        ):
            ok, _msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=Path(td) / "live.json",
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=lambda: t[0],
            )
        self.assertTrue(ok)
        self.assertIn(enroll_success_line("user_1"), spoken)
        i_l = spoken.index(ENROLL_PHRASE_TURN_LEFT)
        i_r = spoken.index(ENROLL_PHRASE_TURN_RIGHT)
        i_c = spoken.index(ENROLL_PHRASE_CENTER)
        i_s = spoken.index(enroll_success_line("user_1"))
        self.assertLess(i_l, i_r)
        self.assertLess(i_r, i_c)
        self.assertLess(i_c, i_s)

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_no_turn_fails_and_saves_nothing(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        pd = _PhaseDetector(LIVE_ENROLL_TARGET_COUNT, stay_frontal=True)
        t = [0.0]

        def _embed(frame_in, lm, onnx_fwd=None, **kwargs):
            pd.n += 1
            t[0] += 0.5
            e = np.random.randn(128).astype(np.float64)
            return (e / np.linalg.norm(e) * 8.0).tolist(), None, 1.0, None

        mock_embed.side_effect = _embed
        spoken: list[str] = []
        cap = MagicMock()
        cap.read.return_value = (True, frame)
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)

        def clock() -> float:
            t[0] += 0.05
            return t[0]

        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=pd,
                fasnet=fasnet,
                facenet=MagicMock(),
                identity="user_1",
                live_path=live_path,
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=clock,
            )
            self.assertFalse(live_path.exists())
        self.assertFalse(ok)
        self.assertTrue(msg.startswith("timeout in left phase"), msg)
        self.assertIn(ENROLL_PHRASE_TURN_LEFT, spoken)
        self.assertNotIn(enroll_success_line("user_1"), spoken)


class DupCameraEnrollTests(unittest.TestCase):
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_dup_camera_reaches_15_within_8s(self, mock_embed: MagicMock) -> None:
        import numpy as np

        class DupCap:
            """Each unique frame is repeated 2-3 times (≈55% dup reads)."""

            def __init__(self) -> None:
                self.unique = 0
                self.repeats = 0

            def read(self):
                if self.repeats <= 0:
                    self.unique += 1
                    self.repeats = 2 + (self.unique % 2)
                self.repeats -= 1
                val = int(self.unique % 250) + 1
                f = np.full((240, 320, 3), val, dtype=np.uint8)
                return True, f

        base_emb = np.random.randn(128).astype(np.float64)
        base_emb = base_emb / np.linalg.norm(base_emb) * 8.0

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            step = int(frame_in[0, 0, 0])
            delta = np.random.randn(128).astype(np.float64) * 0.15
            e = base_emb + delta * max(1, step)
            e = e / np.linalg.norm(e) * 8.0
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.02
            pd.n += 1
            return e.tolist(), SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        pd = _PhaseDetector(LIVE_ENROLL_TARGET_COUNT)
        mock_embed.side_effect = _embed_side_effect
        t = [0.0]
        spoken: list[str] = []

        def clock() -> float:
            return t[0]

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)
            t[0] += 0.05

        reader = LatestFrameReader(DupCap())
        try:
            detector = pd
            fasnet = MagicMock()
            fasnet.analyze_full_frame.return_value = _real_fas()
            facenet = MagicMock()

            with patch(
                "live_enrollment.read_fresh_frame",
                side_effect=_read_fresh_frame,
            ):
                with (
                    tempfile.TemporaryDirectory() as td,
                    patch.object(live_enrollment, "append_enrollment_log",
                                 side_effect=partial(live_enrollment.append_enrollment_log,
                                                     path=Path(td) / "live_enroll_log.jsonl")),
                ):
                    ok, _msg = run_live_enroll_loop(
                        cap=reader,
                        window="t",
                        detector=detector,
                        fasnet=fasnet,
                        facenet=facenet,
                        identity="user_1",
                        live_path=Path(td) / "live.json",
                        poll_key=lambda _ms: 0,
                        interrupt_check=lambda: False,
                        min_interval_s=0.0,
                        speak_fn=speak,
                        clock=clock,
                    )
            self.assertTrue(ok)
            self.assertLess(t[0], 8.0)
            self.assertEqual(spoken[0], ENROLL_PHRASE_START)
            self.assertIn(enroll_success_line("user_1"), spoken)
        finally:
            reader.release()

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_static_camera_fails(self, mock_embed: MagicMock) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        emb = (np.random.randn(128) * 8.0).tolist()
        mock_embed.return_value = (emb, SimpleNamespace(aligned_bgr=frame), 1.0, None)

        class StaticCap:
            def read(self):
                return True, frame.copy()

        spoken: list[str] = []
        cap = MagicMock()
        cap.read.return_value = (True, frame.copy())
        detector = MagicMock()
        detector.detect.return_value = _fake_det()
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        t = [0.0]

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)

        def _embed_tick(frame_in, lm, onnx_fwd=None, **kwargs):
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return emb, SimpleNamespace(aligned_bgr=frame_in), 1.0, None

        mock_embed.side_effect = _embed_tick
        with tempfile.TemporaryDirectory() as td:
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=Path(td) / "live.json",
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=lambda: t[0],
            )
        self.assertFalse(ok)
        self.assertIn("timeout", msg)


class EmptyGalleryTests(unittest.TestCase):
    def test_match_unknown_empty_gallery(self) -> None:
        db = empty_enrollment_db()
        idx = build_enrollment_index(db)
        q = (np.random.randn(128).astype(np.float64) * 8.0).tolist()
        m = match_identity(q, db, threshold=MATCH_THRESHOLD, enrollment_index=idx)
        self.assertFalse(m.recognized)
        self.assertIsNone(m.identity)
        bad, _ = match_to_low_norm_gallery_is_invalid(
            gallery_norm=None, distance=m.best_distance
        )
        self.assertFalse(bad)

    @patch("live_enrollment.embed_with_scrfd_align")
    def test_gallery_refresh_after_enroll_matches(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect
        cap_obj = LiveEnrollmentCapture(identity="user_1", target_count=3)
        det = _fake_det()
        onnx = MagicMock()
        embs = []
        for i in range(3):
            f = np.full_like(frame, i, dtype=np.uint8)
            cap_obj.try_add_frame(
                f,
                det=det,
                fas=_real_fas(),
                onnx_fwd=onnx,
                now=float(i) * (LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05),
            )
            embs.append(cap_obj.embeddings[-1])
        base = empty_enrollment_db()
        merged = merge_enrollment_galleries(base, empty_enrollment_db())
        merged["identities"]["user_1"] = {
            "display_name": "user_1",
            "embeddings": embs,
            "source_images": [],
            "image_fingerprints": [],
        }
        idx = build_enrollment_index(merged)
        m = match_identity(embs[0], merged, enrollment_index=idx)
        self.assertTrue(m.recognized)
        self.assertEqual(m.identity, "user_1")


class TurnPhaseTests(unittest.TestCase):
    def _det_yaw(self, yaw: float):
        det = _fake_det()
        det.faces[0].landmarks = np.array(
            [[30, 40], [70, 40], [50.0 + 40.0 * yaw, 60], [35, 80], [65, 80]],
            dtype=np.float32,
        )
        return det

    def _try(self, phase: str, yaw: float):
        sess = LiveEnrollmentCapture(identity="t")
        sess.phase = phase
        emb = np.ones(128, dtype=np.float32) * 10.0
        with patch(
            "live_enrollment.embed_with_scrfd_align",
            return_value=(emb, None, 0.0, None),
        ) as m:
            ok = sess.try_add_frame(
                np.zeros((120, 120, 3), np.uint8),
                det=self._det_yaw(yaw),
                fas=_real_fas(),
                onnx_fwd=None,
                now=1.0,
            )
        return sess, ok, m

    def test_left_phase(self) -> None:
        sess, ok, m = self._try("left", 0.25)
        self.assertTrue(ok)
        self.assertEqual(len(sess.turned["left"]), 1)
        self.assertEqual(len(sess.turned["right"]), 0)
        self.assertEqual(sess.embeddings, [])
        self.assertEqual(sess.yaws, [])
        self.assertAlmostEqual(sess.turned_yaws["left"][0], 0.25, places=3)
        self.assertIn("max_abs_yaw", m.call_args.kwargs)
        cases = ((-0.25, "wrong_side"), (0.08, "turn_too_small"), (1.0, "turn_too_far"))
        for yaw, reason in cases:
            sess, ok, _ = self._try("left", yaw)
            self.assertFalse(ok)
            self.assertEqual(sess.last_reject, reason)
            self.assertEqual(sess.embeddings, [])
            self.assertEqual(sess.turned["left"], [])

    def test_right_phase(self) -> None:
        sess, ok, _ = self._try("right", -0.25)
        self.assertTrue(ok)
        self.assertEqual(len(sess.turned["right"]), 1)
        self.assertEqual(sess.embeddings, [])
        cases = ((0.25, "wrong_side"), (-0.08, "turn_too_small"), (-1.0, "turn_too_far"))
        for yaw, reason in cases:
            sess, ok, _ = self._try("right", yaw)
            self.assertFalse(ok)
            self.assertEqual(sess.last_reject, reason)

    def test_frontal_phase_unchanged(self) -> None:
        sess, ok, m = self._try("frontal", 0.25)
        self.assertFalse(ok)
        self.assertEqual(sess.last_reject, "not_frontal")
        sess, ok, m = self._try("frontal", 0.0)
        self.assertTrue(ok)
        self.assertNotIn("max_abs_yaw", m.call_args.kwargs)

    def test_phase_done(self) -> None:
        sess = LiveEnrollmentCapture(identity="t", target_count=2)
        self.assertFalse(sess.phase_done())
        sess.embeddings = [[0.0], [1.0]]
        self.assertTrue(sess.phase_done())
        sess.phase = "left"
        self.assertFalse(sess.phase_done())
        sess.turned["left"] = [[0.0]] * LIVE_ENROLL_TURN_COUNT_PER_SIDE
        self.assertTrue(sess.phase_done())
        self.assertTrue(sess.finish_ok())
        self.assertFalse(sess.all_phases_done())

    def test_hint_turn_phase_skips_frontal_check(self) -> None:
        from live_enrollment import (
            ENROLL_HINT_FACE_CAMERA,
            ENROLL_HINT_NONE,
            enroll_hint_for_detection,
        )

        det = self._det_yaw(0.3)
        self.assertEqual(enroll_hint_for_detection(det, phase="left"), ENROLL_HINT_NONE)
        self.assertEqual(enroll_hint_for_detection(det), ENROLL_HINT_FACE_CAMERA)

    def test_spoken_failure_reason_per_phase(self) -> None:
        from live_enrollment import _spoken_failure_reason

        sess = LiveEnrollmentCapture(identity="t")
        sess.reject_stats.note("wrong_side")
        sess.phase = "left"
        self.assertEqual(_spoken_failure_reason(sess, _fake_det()), ENROLL_PHRASE_TURN_LEFT)
        sess.phase = "right"
        self.assertEqual(_spoken_failure_reason(sess, _fake_det()), ENROLL_PHRASE_TURN_RIGHT)


class TurnedSaveTests(unittest.TestCase):
    def _embs(self, n: int) -> list[list[float]]:
        return [(np.random.randn(128) * 3.0).tolist() for _ in range(n)]

    def test_save_with_turned(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "live.json"
            turned = {"left": self._embs(5), "right": self._embs(5)}
            save_live_identity_embeddings(
                "u", self._embs(15), path=path, turned_embeddings=turned
            )
            rec = json.loads(path.read_text(encoding="utf-8"))["identities"]["u"]
            self.assertEqual(len(rec["embeddings"]), 15)
            self.assertEqual(len(rec["turned_embeddings"]["left"]), 5)
            self.assertEqual(len(rec["turned_embeddings"]["right"]), 5)
            idx = build_enrollment_index(load_enrollments(path))
            self.assertEqual(idx["matrices"]["u"].shape[0], 15)

    def test_partial_side_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "live.json"
            turned = {"left": self._embs(5), "right": self._embs(4)}
            with self.assertRaises(ValueError):
                save_live_identity_embeddings(
                    "u", self._embs(15), path=path, turned_embeddings=turned
                )
            self.assertFalse(path.exists())


class FrontalGateAndHintTests(unittest.TestCase):
    def _det_with_nose_x(self, nose_x: float):
        det = _fake_det()
        det.faces[0].landmarks = np.array(
            [[30, 40], [70, 40], [nose_x, 60], [35, 80], [65, 80]], dtype=np.float32
        )
        return det

    def _try(self, det):
        sess = LiveEnrollmentCapture(identity="t")
        emb = np.ones(128, dtype=np.float32) * 10.0
        with patch(
            "live_enrollment.embed_with_scrfd_align",
            return_value=(emb, None, 0.0, None),
        ):
            ok = sess.try_add_frame(
                np.zeros((120, 120, 3), np.uint8),
                det=det,
                fas=_real_fas(),
                onnx_fwd=None,
                now=1.0,
            )
        return sess, ok

    def test_frontal_accepted(self) -> None:
        sess, ok = self._try(self._det_with_nose_x(50.0))
        self.assertTrue(ok)
        self.assertEqual(len(sess.yaws), 1)

    def test_side_face_rejected(self) -> None:
        # yaw = (nose_x - 50) / 40 -> 56 gives 0.15 > 0.10
        sess, ok = self._try(self._det_with_nose_x(56.0))
        self.assertFalse(ok)
        self.assertEqual(sess.last_reject, "not_frontal")
        self.assertEqual(sess.reject_stats.dominant(), "not_frontal")

    def test_hint_for_detection(self) -> None:
        from live_enrollment import (
            ENROLL_HINT_FACE_CAMERA,
            ENROLL_HINT_MULTI_FACE,
            ENROLL_HINT_NO_FACE,
            ENROLL_HINT_NONE,
            enroll_hint_for_detection,
        )

        self.assertEqual(
            enroll_hint_for_detection(_fake_det(face_count=0, decision="NO_FACE")),
            ENROLL_HINT_NO_FACE,
        )
        self.assertEqual(
            enroll_hint_for_detection(_fake_det(face_count=2, decision="MULTI")),
            ENROLL_HINT_MULTI_FACE,
        )
        self.assertEqual(
            enroll_hint_for_detection(self._det_with_nose_x(56.0)),
            ENROLL_HINT_FACE_CAMERA,
        )
        self.assertEqual(
            enroll_hint_for_detection(self._det_with_nose_x(50.0)), ENROLL_HINT_NONE
        )

    def test_hint_persistence_cooldown_and_busy(self) -> None:
        from live_enrollment import (
            ENROLL_HINT_FACE_CAMERA,
            ENROLL_HINT_NONE,
            ENROLL_PHRASE_FACE_CAMERA,
            _EnrollHintState,
            _maybe_speak_enroll_hint,
        )

        class Seq:
            def __init__(self) -> None:
                self.said: list[str] = []
                self.busy = False

            def idle(self) -> bool:
                return not self.busy

            def say(self, p: str) -> None:
                self.said.append(p)

        seq = Seq()
        st = _EnrollHintState()
        h = ENROLL_HINT_FACE_CAMERA
        f = _maybe_speak_enroll_hint
        self.assertFalse(f(st, h, 10.0, seq, started=True))
        self.assertFalse(f(st, h, 10.9, seq, started=True))
        # not started: never speaks
        self.assertFalse(f(st, h, 11.5, seq, started=False))
        # busy sequencer
        seq.busy = True
        self.assertFalse(f(st, h, 11.5, seq, started=True))
        seq.busy = False
        self.assertTrue(f(st, h, 11.6, seq, started=True))
        self.assertEqual(seq.said, [ENROLL_PHRASE_FACE_CAMERA])
        # cooldown
        self.assertFalse(f(st, h, 13.0, seq, started=True))
        self.assertTrue(f(st, h, 14.7, seq, started=True))
        # reset via NONE then persistence restarts
        self.assertFalse(f(st, ENROLL_HINT_NONE, 20.0, seq, started=True))
        self.assertFalse(f(st, h, 20.5, seq, started=True))
        self.assertFalse(f(st, h, 21.4, seq, started=True))
        self.assertTrue(f(st, h, 21.6, seq, started=True))


if __name__ == "__main__":
    unittest.main()
