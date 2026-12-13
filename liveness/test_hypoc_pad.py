"""Hyp-OC integration contracts, using synthetic frames and fake models only."""
import os
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from research_e2e_pad import (HypOCWorker, HypOCPadWindowBuffer, HYPOC_REAL_MIN,
                              select_pad_backend, hypoc_real_min)
from c2_sentences import word_errors
from c2_voice import CONFIG, Sentence, analyze_response
from test_c2_voice import capture, gallery, FakeEngine


class BackendTests(unittest.TestCase):
    def test_default_env_cli_and_invalid(self):
        from live_research_e2e_auth import build_arg_parser
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(select_pad_backend(), 'hypoc')
            args = build_arg_parser().parse_args([])
            self.assertEqual(select_pad_backend(args.pad_backend), 'hypoc')
        with patch.dict(os.environ, VIGIL_PAD_BACKEND='fasnet'):
            self.assertEqual(select_pad_backend(), 'fasnet')
            args = build_arg_parser().parse_args(['--pad-backend', 'hypoc'])
            self.assertEqual(select_pad_backend(args.pad_backend), 'hypoc')
        with self.assertRaises(ValueError):
            select_pad_backend('bad')

    def test_threshold_override_and_invalid(self):
        with patch.dict(os.environ, VIGIL_HYPOC_REAL_MIN='.2'):
            self.assertEqual(hypoc_real_min(), .2)
        with patch.dict(os.environ, VIGIL_HYPOC_REAL_MIN='nan'):
            with self.assertRaises(ValueError):
                hypoc_real_min()

    def test_no_fasnet_construction_or_warmup(self):
        from auth_pipeline import FriendAuthPipeline
        face = SimpleNamespace(warm_up=lambda: None, init_ms=0)
        with patch('auth_pipeline.FasNetLiveness', side_effect=AssertionError('FasNet constructed')):
            pipeline = FriendAuthPipeline(None, facenet=face, enable_fasnet=False)
            with patch.object(pipeline, 'reload_enrollments'):
                pipeline.warm_up()
            self.assertIsNone(pipeline.fasnet)


class WindowTests(unittest.TestCase):
    def decision(self, scores):
        buf = HypOCPadWindowBuffer(real_min=HYPOC_REAL_MIN)
        for i, score in enumerate(scores):
            buf.add(perf_t=float(i), eval_row=dict(face_decision='FACE_OK', pad_hypoc=score))
        return buf.decide_current()

    def test_median_not_min_or_mean_and_boundary(self):
        self.assertEqual(self.decision([0., .157, .158]).state, 'REAL')
        self.assertEqual(self.decision([.1, .15, 1.]).state, 'SPOOF')

    def test_insufficient_and_nonfinite(self):
        for scores in ([], [.9, .9], [.9, None, .9], [.9, float('nan'), .9]):
            self.assertEqual(self.decision(scores).state, 'INVALID')

    def test_five_second_window_and_late_results_isolation(self):
        buf = HypOCPadWindowBuffer()
        old = dict(face_decision='FACE_OK', pad_hypoc=.9)
        self.assertIsNone(buf.add(perf_t=10., eval_row=old))
        self.assertIsNone(buf.add(perf_t=12., eval_row=dict(old)))
        result = buf.add(perf_t=15., eval_row=dict(old))
        self.assertEqual((result.state, result.n_valid), ('REAL', 3))
        old['pad_hypoc'] = .01
        self.assertEqual(buf.decide_current().n_valid, 0)


class WorkerTests(unittest.TestCase):
    def test_enrollment_skips_busy_worker(self):
        started, release = threading.Event(), threading.Event()
        def score(*args):
            started.set()
            if not release.wait(2):
                raise RuntimeError('test release timeout')
            return .8
        worker = HypOCWorker(lambda: SimpleNamespace(score=score))
        row, skipped, scope = {}, {}, object()
        try:
            self.assertTrue(worker.submit(np.zeros((2, 2, 3)), [0, 0, 2, 2], 0., row, scope,
                                          skip_if_busy=True))
            self.assertTrue(started.wait(2))
            self.assertFalse(worker.submit(np.zeros((2, 2, 3)), [0, 0, 2, 2], 1., skipped, scope,
                                           skip_if_busy=True))
            release.set()
            self.assertTrue(worker.finish(scope, timeout=3.))
            self.assertEqual(row['pad_hypoc'], .8)
            self.assertNotIn('pad_hypoc', skipped)
        finally:
            release.set()
            worker.close()

    def test_busy_keeps_only_newest_pending_and_source_timestamp(self):
        started, release = threading.Event(), threading.Event()
        calls = []
        def score(frame, box):
            calls.append((int(frame[0,0,0]), box))
            if len(calls) == 1:
                started.set()
                if not release.wait(2):
                    raise RuntimeError('test release timeout')
            return .8
        worker = HypOCWorker(lambda: SimpleNamespace(score=score))
        rows = [dict(pad_hypoc=None) for _ in range(3)]
        scope = object()
        try:
            worker.submit(np.zeros((2,2,3)), [1,2,3,4], 10, rows[0], scope)
            self.assertTrue(started.wait(2))
            worker.submit(np.ones((2,2,3)), [1,2,3,4], 11, rows[1], scope)
            worker.submit(np.full((2,2,3), 2), [1,2,3,4], 12, rows[2], scope)
            release.set()
            self.assertTrue(worker.finish(scope))
            self.assertEqual(calls, [(0, [1,2,4,6]), (2, [1,2,4,6])])
            self.assertIsNone(rows[1]['pad_hypoc'])
            self.assertEqual(rows[2]['pad_hypoc_perf_t'], 12)
        finally:
            release.set()
            worker.close()

    def test_errors_are_unusable_and_callback_does_not_kill_worker(self):
        worker = HypOCWorker(lambda: SimpleNamespace(score=lambda *a: float('nan')))
        row, scope = {}, object()
        try:
            worker.submit(np.zeros((2,2,3)), [1,2,3,4], 3, row, scope,
                          lambda r: (_ for _ in ()).throw(RuntimeError()))
            self.assertTrue(worker.finish(scope))
            self.assertIn('pad_hypoc_error', row)
            self.assertTrue(worker.thread.is_alive())
        finally:
            worker.close()


class VoiceTests(unittest.TestCase):
    def check(self, scores, text=None, speaker=None, enrollment=False):
        cap = capture()
        cap.pad_backend = 'hypoc'
        cap.faces = [replace(f, pad_real=None, pad_spoof=None, pad_backend='hypoc') for f in cap.faces]
        cap.hypoc_rows = [dict(pad_hypoc=s) for s in scores]
        engine = FakeEngine()
        if text is not None:
            engine.text = text
        if speaker is not None:
            engine.speaker = speaker
        with patch('c2_voice.lip_score', return_value=dict(score=.8, lag_ms=0)):
            return analyze_response(cap, sentence=Sentence(1, FakeEngine.text),
                                    expected_user='seif', gallery=gallery(), engine=engine,
                                    enrollment=enrollment)[0]

    def test_hypoc_veto_after_voice_values(self):
        result = self.check([.01, .02, .9])
        self.assertEqual(result.fail_reason, 'pad_spoof')
        self.assertTrue(result.words_ok and result.speaker_ok and result.lipsync_ok)
        self.assertEqual(result.pad_hypoc_n, 3)
        self.assertEqual(result.pad_hypoc_median, .02)
        self.assertTrue(self.check([.01, .157, .9]).passed)

    def test_fewer_than_three_no_veto(self):
        for scores in ([], [.01], [.01, .02]):
            self.assertTrue(self.check(scores).passed)

    def test_enrollment_uses_hypoc_median_veto(self):
        self.assertEqual(self.check([.01, .02, .9], enrollment=True).fail_reason, 'pad_spoof')
        self.assertTrue(self.check([.01, .8, .9], enrollment=True).passed)

    def test_enrollment_without_capture_scores_logs_zero(self):
        import io
        from contextlib import redirect_stdout
        output = io.StringIO()
        with redirect_stdout(output):
            result = self.check([], enrollment=True)
        self.assertTrue(result.passed)
        self.assertEqual(result.pad_hypoc_n, 0)
        self.assertIn('c2_pad_hypoc_n=0', output.getvalue())

    def test_word_error_examples(self):
        for reference, hypothesis, errors in (
                ('He', 'We', 1), ('The baby was', 'the way we are', 3),
                ('girl was', 'girl who was', 1)):
            self.assertEqual(word_errors(reference, hypothesis), errors)
            engine = FakeEngine()
            engine.text = hypothesis
            with patch('c2_voice.lip_score', return_value=dict(score=.8, lag_ms=0)):
                result = analyze_response(capture(), sentence=Sentence(1, reference),
                                         expected_user='seif', gallery=gallery(), engine=engine)[0]
            self.assertEqual(result.word_errors, errors)
            self.assertEqual(result.words_ok, errors <= 2)

    def test_speaker_boundary(self):
        self.assertEqual(CONFIG.speaker_cosine_min, .55)
        for score, passed in ((.55, True), (.5499, False)):
            speaker = np.zeros(256, dtype=np.float64)
            speaker[0], speaker[2] = score, np.sqrt(1-score*score)
            result = self.check([.9]*3, speaker=speaker)
            self.assertEqual(result.speaker_ok, passed)

    def test_hud_fields(self):
        from research_e2e_hud import pad_backend_hud_lines
        self.assertEqual(pad_backend_hud_lines('hypoc', .2, 4, .157, 'REAL'),
                         ('PAD backend: hypoc  verdict=REAL', 'Hyp-OC median=0.200  scores=4',
                          'Hyp-OC REAL >= 0.157'))

    def test_preflight_weights_without_model(self):
        from preflight_c2 import check_hypoc_weights
        from pad_extra_models import WEIGHTS
        with patch('pad_extra_models.ExtraPAD', side_effect=AssertionError('model load')):
            with patch('pathlib.Path.is_file', return_value=True):
                self.assertEqual(check_hypoc_weights(), str(WEIGHTS['hypoc_oulu_x255']))
            with patch('pathlib.Path.is_file', return_value=False):
                with self.assertRaises(FileNotFoundError):
                    check_hypoc_weights()


class ResearchIntegrationTests(unittest.TestCase):
    def test_c1_gesture_completes_without_fasnet_and_requires_fresh_pad(self):
        import research_e2e_challenge1 as c1
        from research_e2e_decision import route_after_challenge1, E2EPhase
        from test_research_c1_steps import _World, _FirstChoiceRng
        world = _World()
        pipeline = SimpleNamespace(fasnet=None, face_detector=world,
                                   process_verified_frame=lambda f: self.fail('FasNet diagnostic called'))
        timing = c1.ResearchChallenge1Timing(baseline_ms=0, hold_ms=1,
                    post_speech_pause_s=0, step_pause_s=0, step_timeout_ms=5000)
        with patch.object(c1.cv2, 'imshow'), patch.object(c1.cv2, 'waitKey', return_value=-1):
            result = c1.run_research_challenge1_interactive(
                pipeline, world, timing=timing, speak=False, n_steps=1,
                rng=_FirstChoiceRng(), on_prompt=lambda *a: setattr(world, 'yaw', .3))
        self.assertTrue(result.succeeded_gesture)
        route = route_after_challenge1(succeeded_gesture=result.succeeded_gesture,
                                      fail_reason=result.fail_reason.value)
        self.assertEqual(route.phase, E2EPhase.RECENTERING_POST_C1)
        self.assertIsNone(result.outcome)

    def test_face_verifier_hypoc_keeps_identity_and_samples_without_fasnet(self):
        from c2_voice import FaceVerifier, face_failure
        face = SimpleNamespace(x1=2, y1=3, x2=12, y2=15, bbox=(2,3,10,12), landmarks=np.zeros((5,2)))
        detector = SimpleNamespace(detect=lambda f: SimpleNamespace(face_count=1, faces=[face]))
        engine = SimpleNamespace(mouth_from_bbox=lambda *a: .1)
        facenet = SimpleNamespace(_onnx_fwd=None)
        fasnet = SimpleNamespace(analyze_full_frame=lambda *a: self.fail('FasNet inference'))
        evidence = SimpleNamespace(usable_for_match=True, embedding=np.ones(128))
        match = SimpleNamespace(best_identity_candidate='seif', best_distance=5.)
        from unittest.mock import Mock
        worker, rows, scope = Mock(), [], object()
        verifier = FaceVerifier(engine=engine, detector=detector, fasnet=fasnet, facenet=facenet,
                                gallery={}, enrollment_index={}, pad_backend='hypoc',
                                hypoc_worker=worker, hypoc_rows=rows, hypoc_scope=scope)
        with patch('research_facenet_evidence.evaluate_research_facenet_evidence_scrfd', return_value=evidence), \
             patch('c2_voice.match_identity', return_value=match), \
             patch('research_facenet_diag.nearest_gallery_hit', return_value=SimpleNamespace(gallery_norm=8.)), \
             patch('research_facenet_evidence.match_to_low_norm_gallery_is_invalid', return_value=(False, '')):
            observation = verifier(np.zeros((20,20,3)), 42.)
        self.assertEqual(face_failure(observation, 'seif'), '')
        self.assertEqual(observation.pad_backend, 'hypoc')
        self.assertEqual(worker.submit.call_args.args[1:3], ((2,3,10,12), 42.))
        self.assertEqual(len(rows), 1)

    def test_recorded_scores_retain_source_frame_and_metadata(self):
        import json
        import tempfile
        from pathlib import Path
        from research_recording import AttemptRecorder
        from session_research_log import SessionResearchLabels
        from live_research_e2e_auth import AttemptState
        attempt = AttemptState(pad_backend='hypoc', pad_hypoc_threshold=.157)
        attempt.session_id = 'fake_hypoc_session'
        with tempfile.TemporaryDirectory() as temp:
            recorder = AttemptRecorder(temp, attempt, labels=SessionResearchLabels(),
                                       thresholds={}, camera_source='fake')
            recorder.frame(np.full((20,20,3), 100, dtype=np.uint8))
            binding = recorder.binding()
            recorder.window(10.)
            recorder.evaluation(dict(face_decision='FACE_OK', pad_hypoc=None),
                                bbox=[1,2,5,6], window_id=10.)
            recorder.hypoc_score(dict(pad_hypoc=.2, pad_hypoc_perf_t=11.,
                                      pad_hypoc_threshold=.157, perf_t=11.), binding)
            recorder.event('window_close', window_id=10., pad_hypoc_median=.2)
            recorder.finish('ACCEPT', 'fake')
            recorder.close()
            root = Path(temp) / attempt.session_id
            rows = [json.loads(line) for line in (root/'per_frame.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['frame_idx'], binding[1]['frame_idx'])
            self.assertEqual(rows[0]['pad_hypoc'], .2)
            self.assertEqual(rows[0]['pad_hypoc_perf_t'], 11.)
            self.assertEqual(rows[0]['pad_hypoc_median'], .2)
            meta = json.loads((root/'meta.json').read_text())
            self.assertEqual(meta['pad_backend'], 'hypoc')
            self.assertEqual(meta['pad_hypoc_threshold'], .157)


class HypOCRunnerTests(unittest.TestCase):
    def test_actual_runner_with_fake_hypoc_has_no_fasnet_inference(self):
        import contextlib
        import io
        import live_research_e2e_auth as runner
        from test_research_e2e import SessionLoopSmokeTests
        decisions = []
        original_route = runner._apply_pad_route
        def route(*args, **kwargs):
            original_route(*args, **kwargs)
            decisions.append(args[0].last_decision.value)
        class FakeWorker:
            def submit(self, frame, bbox, stamp, row, scope, callback=None):
                row.update(pad_hypoc=.8, pad_hypoc_perf_t=stamp)
                return True
            def close(self):
                pass
        def fast_add(buf, *, perf_t, eval_row):
            if buf.window_t0_perf is None:
                buf.window_t0_perf = perf_t
            buf.frames.append(eval_row)
            if len(buf.frames) >= 6:
                decision = buf.decide_current()
                buf.reset()
                return decision
        case = SessionLoopSmokeTests('test_real_match_accepts_without_challenge1')
        case.pad_backend = 'hypoc'
        try:
            case.setUp()
            with patch.object(runner, 'HypOCWorker', FakeWorker), \
                 patch.object(HypOCPadWindowBuffer, 'add', fast_add), \
                 patch.object(runner, '_apply_pad_route', side_effect=route), \
                 patch('auth_pipeline.FasNetLiveness', side_effect=AssertionError('FasNet load')), \
                 contextlib.redirect_stdout(io.StringIO()):
                case.test_real_match_accepts_without_challenge1()
        finally:
            case.doCleanups()
        self.assertIn('ACCEPT', decisions)
