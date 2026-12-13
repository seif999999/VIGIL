"""Integration-style live enrollment tests (runner path, real types, mocked I/O)."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
from functools import partial

import live_enrollment
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from facenet_identity import build_enrollment_index, empty_enrollment_db
from fasnet_liveness import FasNetClass, FasNetResult
from live_enrollment import (
    ENROLL_PHRASE_START,
    LIVE_ENROLL_MIN_SAMPLE_SPACING_S,
    LIVE_ENROLL_TARGET_COUNT,
    EnrollSpeechSequencer,
    enroll_success_line,
    run_live_enroll_loop,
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


class RecordingSpeak:
    """Fake TTS: records non-overlapping (start, end) intervals per phrase."""

    def __init__(self, clock: list[float]) -> None:
        self._clock = clock
        self.intervals: list[tuple[str, float, float]] = []
        self._active_end = 0.0
        self.start_latencies: list[float] = []

    def __call__(self, text: str, *, blocking: bool = False) -> None:
        start = self._clock[0]
        if start < self._active_end:
            raise AssertionError(f"overlapping speech at {start} before {self._active_end}")
        dur = 0.4 + len(text) * 0.02
        end = start + dur
        self._active_end = end
        self.intervals.append((text, start, end))
        self.start_latencies.append(0.0)
        self._clock[0] = end


class RunnerPathEnrollTests(unittest.TestCase):
    """Same wiring as live_research_e2e_auth._try_live_enroll_key."""

    def setUp(self) -> None:
        patch("cv2.imshow").start()
        patch("cv2.namedWindow").start()

    def tearDown(self) -> None:
        patch.stopall()

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 3)
    @patch("live_enrollment.LIVE_ENROLL_TIMEOUT_S", 2.0)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_empty_gallery_pipeline_succeeds(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

        t = [0.0]

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect

        def clock() -> float:
            return t[0]

        def tick() -> None:
            t[0] += 0.05

        speak = RecordingSpeak(t)
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            tick()
            n["i"] += 1
            if n["i"] > 40:
                return False, None
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        detector = MagicMock()
        detector.detect.return_value = _fake_det()
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        pipeline_enrollments = empty_enrollment_db()
        self.assertEqual(len(build_enrollment_index(pipeline_enrollments)["matrices"]), 0)
        interrupt = InterruptFlag()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(live_enrollment, "append_enrollment_log",
                         side_effect=partial(live_enrollment.append_enrollment_log,
                                             path=Path(td) / "live_enroll_log.jsonl")),
        ):
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=live_path,
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: interrupt.is_set or n["i"] >= 40,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=clock,
                turn_phases=False,
            )
            self.assertTrue(ok, msg)
            self.assertTrue(live_path.is_file())

    @patch("live_enrollment.LIVE_ENROLL_TIMEOUT_S", 0.35)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_failure_prints_dominant_pad_reject(self, mock_embed: MagicMock) -> None:
        mock_embed.return_value = (None, SimpleNamespace(aligned_bgr=None), 0.0, "fail")
        t = [0.0]

        def clock() -> float:
            return t[0]

        speak = RecordingSpeak(t)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.08
            return True, frame

        cap.read.side_effect = read_side_effect
        detector = MagicMock()
        detector.detect.return_value = _fake_det()
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            with redirect_stderr(buf):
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
                    clock=clock,
                )
        self.assertFalse(ok)
        err = buf.getvalue()
        self.assertIn("reject_summary", err)
        self.assertIn("scrfd_align", err)

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 3)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_enroll_speaks_exactly_start_and_success(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        t = [0.0]
        spoken: list[str] = []

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)
            t[0] += 0.2

        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(live_enrollment, "append_enrollment_log",
                         side_effect=partial(live_enrollment.append_enrollment_log,
                                             path=Path(td) / "live_enroll_log.jsonl")),
        ):
            ok, _ = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=MagicMock(detect=MagicMock(return_value=_fake_det())),
                fasnet=MagicMock(analyze_full_frame=MagicMock(return_value=_real_fas())),
                facenet=MagicMock(),
                identity="user_1",
                live_path=Path(td) / "live.json",
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: n["i"] >= 40,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=lambda: t[0],
                turn_phases=False,
            )
        self.assertTrue(ok)
        self.assertEqual(
            [p for p in spoken if p in (ENROLL_PHRASE_START, enroll_success_line("user_1"))],
            [ENROLL_PHRASE_START, enroll_success_line("user_1")],
        )


    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 2)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_ui_ticks_while_face_eval_pending(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        t = [0.0]
        gate = threading.Event()
        imshow_calls = {"n": 0}

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect

        def slow_detect(frame_in):
            gate.wait(timeout=2.0)
            return _fake_det()

        def tracked_imshow(*_args, **_kwargs):
            imshow_calls["n"] += 1

        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.02
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        detector = MagicMock()
        detector.detect.side_effect = slow_detect
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()

        def release_gate() -> None:
            threading.Timer(0.15, gate.set).start()

        release_gate()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(live_enrollment, "append_enrollment_log",
                         side_effect=partial(live_enrollment.append_enrollment_log,
                                             path=Path(td) / "live_enroll_log.jsonl")),
            patch("live_enrollment.cv2.imshow", side_effect=tracked_imshow),
        ):
            ok, _ = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=Path(td) / "live.json",
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: n["i"] > 120,
                min_interval_s=0.0,
                speak_fn=lambda text, *, blocking=False: None,
                clock=lambda: t[0],
                turn_phases=False,
                auth_mode="random_voice",
            )
        self.assertTrue(ok)
        self.assertGreater(imshow_calls["n"], 3)

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 2)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_esc_cancel_does_not_save(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        t = [0.0]

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.02
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect

        esc = {"sent": False}

        def poll_esc_first(_ms: int) -> int:
            if not esc["sent"]:
                esc["sent"] = True
                return 27
            return 0

        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=MagicMock(detect=MagicMock(return_value=_fake_det())),
                fasnet=MagicMock(analyze_full_frame=MagicMock(return_value=_real_fas())),
                facenet=MagicMock(),
                identity="user_1",
                live_path=live_path,
                poll_key=poll_esc_first,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=lambda text, *, blocking=False: None,
                clock=lambda: t[0],
                turn_phases=False,
            )
            self.assertFalse(ok)
            self.assertIn("aborted", msg)
            self.assertFalse(live_path.is_file())

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 2)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_phase_complete_skips_extra_samples_on_fresh_frames(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        t = [0.0]
        accepted = {"n": 0}

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            accepted["n"] += 1
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.02
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                live_enrollment,
                "append_enrollment_log",
                side_effect=partial(
                    live_enrollment.append_enrollment_log,
                    path=Path(td) / "live_enroll_log.jsonl",
                ),
            ),
        ):
            ok, _ = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=MagicMock(detect=MagicMock(return_value=_fake_det())),
                fasnet=MagicMock(analyze_full_frame=MagicMock(return_value=_real_fas())),
                facenet=MagicMock(),
                identity="user_1",
                live_path=Path(td) / "live.json",
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: n["i"] > 200,
                min_interval_s=0.0,
                speak_fn=lambda text, *, blocking=False: None,
                clock=lambda: t[0],
                turn_phases=False,
            )
        self.assertTrue(ok)
        self.assertLessEqual(accepted["n"], LIVE_ENROLL_TARGET_COUNT + 1)

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 2)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_q_abort_during_pending_eval_latched_in_gui_pulse(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        t = [0.0]
        started = threading.Event()
        release = threading.Event()

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            t[0] += LIVE_ENROLL_MIN_SAMPLE_SPACING_S + 0.05
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect

        def slow_detect(frame_in):
            started.set()
            release.wait(timeout=2.0)
            return _fake_det()

        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.02
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect

        def poll_side_effect(_ms: int) -> int:
            if started.is_set():
                release.set()
                return ord("q")
            return 0

        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=MagicMock(detect=MagicMock(side_effect=slow_detect)),
                fasnet=MagicMock(analyze_full_frame=MagicMock(return_value=_real_fas())),
                facenet=MagicMock(),
                identity="user_1",
                live_path=live_path,
                poll_key=poll_side_effect,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=lambda text, *, blocking=False: None,
                clock=lambda: t[0],
                turn_phases=False,
            )
        self.assertTrue(started.is_set())
        self.assertFalse(ok)
        self.assertIn("aborted", msg)
        self.assertFalse(live_path.is_file())


class HypOCEnrollmentTests(unittest.TestCase):
    def test_both_runner_entry_points_pass_hypoc_worker_without_constructing_fasnet(self):
        from contextlib import ExitStack, redirect_stdout
        import live_research_e2e_auth as runner
        from test_research_e2e import SessionLoopSmokeTests

        for enrollment_only in (False, True):
            with self.subTest(enrollment_only=enrollment_only), \
                 tempfile.TemporaryDirectory() as td, ExitStack() as stack:
                args = runner.build_arg_parser().parse_args([
                    '--pad-backend', 'hypoc', '--mode', 'passive', '--no-tts',
                    '--enroll-name', 'test', '--live-enrollments-path', str(Path(td) / 'live.json'),
                ] + (['--enrollment-only'] if enrollment_only else []))
                frame = np.zeros((120, 160, 3), np.uint8)
                camera = MagicMock()
                camera.read.return_value = (True, frame)
                camera.end_of_stream = False
                detector = MagicMock()
                detector.detect.return_value = _fake_det(face_count=0, decision='NO_FACE')
                worker = MagicMock()
                keys = iter([ord('e'), ord('q')])
                patches = [
                    patch('session_shutdown._OPENCV_UI_CLOSED', False),
                    patch('auth_pipeline.FasNetLiveness', side_effect=AssertionError('FasNet constructed')),
                    patch('auth_pipeline.FaceNetIdentity', return_value=MagicMock()),
                    patch('auth_pipeline.load_enrollments', return_value=empty_enrollment_db()),
                    patch.object(runner, 'load_live_enrollments', return_value=empty_enrollment_db()),
                    patch.object(runner, 'create_scrfd_detector', return_value=detector),
                    patch.object(runner, 'HypOCWorker', return_value=worker),
                    patch.object(runner, '_open_camera', return_value=camera),
                    patch.object(runner, 'LatestFrameReader', SessionLoopSmokeTests._FrameReader),
                    patch.object(runner, 'ResearchDisplayLoop', SessionLoopSmokeTests._StubDisplayLoop),
                    patch.object(runner, 'prewarm_tts'),
                    patch.object(runner, 'preview_window_closed', return_value=False),
                    patch.object(runner, 'poll_key_code', side_effect=lambda *a: next(keys, ord('q'))),
                    patch.object(runner.cv2, 'namedWindow'),
                    patch.object(runner.cv2, 'imshow'),
                    patch.object(runner.cv2, 'destroyAllWindows'),
                ]
                for p in patches:
                    stack.enter_context(p)
                enroll = stack.enter_context(patch.object(runner, 'run_live_enroll_loop',
                                                          return_value=(False, 'fake_enroll')))
                stack.enter_context(redirect_stdout(io.StringIO()))
                self.assertEqual(runner.run_session(args, InterruptFlag()), 0)
                enroll.assert_called_once()
                self.assertEqual(enroll.call_args.kwargs['pad_backend'], 'hypoc')
                self.assertIs(enroll.call_args.kwargs['hypoc_worker'], worker)
                self.assertIsNone(enroll.call_args.kwargs['fasnet'])

    def run_capture(self, scores, *, turns=False, backend="hypoc"):
        import json
        from research_e2e_pad import hypoc_real_min

        t, calls, pending, phases = [0.0], [], [], []
        frame = np.zeros((120, 160, 3), np.uint8)
        worker = MagicMock()

        def submit(image, bbox, stamp, row, scope, *, skip_if_busy):
            self.assertTrue(skip_if_busy)
            calls.append((bbox, scope))
            pending.append(row)
            return True

        def finish(scope, timeout):
            self.assertEqual(timeout, 3.0)
            self.assertTrue(all(s is scope for _, s in calls))
            for row, score in zip(pending, scores):
                row['pad_hypoc'] = score
            return True

        worker.submit.side_effect, worker.finish.side_effect = submit, finish
        fasnet = MagicMock()
        fasnet.analyze_full_frame.side_effect = AssertionError("FasNet inference")
        if backend == "fasnet":
            fasnet.analyze_full_frame.side_effect = None
            fasnet.analyze_full_frame.return_value = _real_fas()

        def embed(image, lm, **kwargs):
            t[0] += .2
            e = np.zeros(128)
            e[len(phases) % 128] = 8.0
            phases.append(bool(kwargs))
            return e.tolist(), None, 0., None

        def pose(lm):
            n = len(phases)
            yaw = 0. if n < 3 else .25 if n < 8 else -.25
            return SimpleNamespace(yaw=yaw), yaw == 0.

        with tempfile.TemporaryDirectory() as td, \
             patch('auth_pipeline.FasNetLiveness', side_effect=AssertionError('FasNet constructed')), \
             patch('live_enrollment.LIVE_ENROLL_TARGET_COUNT', 3), \
             patch('live_enrollment.embed_with_scrfd_align', side_effect=embed), \
             patch('live_enrollment.enroll_pose_if_frontal', side_effect=pose), \
             patch('live_enrollment.append_enrollment_log') as log, \
             patch('live_enrollment.purge_laptop_speech'), \
             patch('live_enrollment.cv2.imshow'):
            path = Path(td) / 'live.json'
            result = run_live_enroll_loop(
                cap=SimpleNamespace(read=lambda: (True, frame)), window='test',
                detector=SimpleNamespace(detect=lambda _: _fake_det()), fasnet=fasnet,
                facenet=SimpleNamespace(_onnx_fwd=None), identity='test', live_path=path,
                poll_key=lambda _: -1, interrupt_check=lambda: len(phases) > 20,
                min_interval_s=0., speak_fn=lambda *a, **k: None,
                clock=lambda: t[0], turn_phases=turns, pad_backend=backend,
                hypoc_worker=worker,
            )
            saved = json.loads(path.read_text()) if path.exists() else None
            if backend == 'hypoc':
                fasnet.analyze_full_frame.assert_not_called()
                worker.finish.assert_called_once()
                self.assertEqual(len(calls), 3)  # accepted frontal only, no turns
                self.assertEqual(calls[0][0], (10, 10, 100, 100))
                metadata = log.call_args.kwargs['pad_metadata']
                self.assertEqual(metadata['pad_hypoc_threshold'], hypoc_real_min())
            else:
                self.assertEqual(fasnet.analyze_full_frame.call_count, len(phases))
                worker.submit.assert_not_called()
            return result, saved, len(phases)

    def test_hypoc_median_success_and_turns_skip_pad(self):
        result, saved, count = self.run_capture([0., .8, .9], turns=True)
        self.assertEqual(result, (True, 'saved'))
        self.assertEqual(count, 13)
        self.assertEqual(saved['identities']['test']['enrollment_pad']['pad_hypoc_median'], .8)

    def test_hypoc_spoof_never_writes_or_starts_turns(self):
        result, saved, count = self.run_capture([.01, .02, .9], turns=True)
        self.assertEqual(result, (False, 'pad_hypoc_spoof'))
        self.assertIsNone(saved)
        self.assertEqual(count, 3)

    def test_hypoc_insufficient_never_writes(self):
        for scores in ([], [.9, .9], [.9, float('nan'), .9]):
            with self.subTest(scores=scores):
                result, saved, _ = self.run_capture(scores)
                self.assertEqual(result, (False, 'pad_hypoc_insufficient'))
                self.assertIsNone(saved)

    def test_hypoc_threshold_override_and_boundary(self):
        with patch.dict('os.environ', VIGIL_HYPOC_REAL_MIN='.8'):
            self.assertTrue(self.run_capture([.1, .8, .9])[0][0])
            self.assertEqual(self.run_capture([.1, .79, .9])[0][1], 'pad_hypoc_spoof')

    def test_fasnet_backend_keeps_existing_gate(self):
        result, saved, _ = self.run_capture([], backend='fasnet')
        self.assertTrue(result[0])
        self.assertNotIn('enrollment_pad', saved['identities']['test'])


if __name__ == "__main__":
    unittest.main()
