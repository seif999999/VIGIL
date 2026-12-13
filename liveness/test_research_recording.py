"""Robot-free recording/replay integration and observer failure isolation."""
import csv
import json
import tempfile
import threading
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from live_research_e2e_auth import (
    AttemptState, RESEARCH_CONTINUITY, _apply_pad_route, _finish_c2_attempt,
    _flush_session_jsonl, _init_attempt_session, _reset_attempt, build_arg_parser,
)
from c2_voice import C2Result, VoiceCapture
from research_e2e_decision import E2EPhase, frozen_pad_banner
from research_e2e_pad import FrozenPadWindowBuffer, eval_from_observation
from research_recording import AttemptRecorder, RecordingFrameReader, observer_call
from research_e2e_perf import LatestFrameReader
from replay_variants import (DEFAULT_GRID, PRESETS, Variant, evaluate, first_window, identity_summary, main,
                             motion_percent, pad_state, read_jsonl, replay_attempt,
                             variants_from_grid, wilson)
from session_research_log import (ATTACK_TYPES, SessionResearchLabels,
                                  build_session_attempt_record, labels_from_args)


class RecordingReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.labels = SessionResearchLabels(participant='test', condition='dim')
        self.attempt = AttemptState(identity_agg_policy='median', auth_mode='passive')
        _init_attempt_session(self.attempt)
        self.rec = AttemptRecorder(self.root/'records', self.attempt, labels=self.labels,
            thresholds=dict(frozen_pad_banner(identity_agg_policy='median'), continuity=asdict(RESEARCH_CONTINUITY)),
            camera_source='synthetic')
        self.attempt.recorder = self.rec
        self.addCleanup(self.rec.close)

    def window(self, *, t0=100., real=.999, distance=5., no_face=False, count=6, moving=False):
        buf = FrozenPadWindowBuffer()
        for i in range(count):
            frame = np.full((32, 40, 3), 127, dtype=np.uint8)
            self.rec.frame(frame)
            self.attempt.frame_seq += 1
            diag = dict(frame_seq=self.attempt.frame_seq, l2=distance+i*.001,
                        cand='person', embed_norm=12., crop_sha256_12=f'{t0}-{i}')
            if not no_face:
                self.attempt.distances_in_window.append((diag['l2'], 'person'))
                self.attempt.facenet_eval_diags.append(diag)
            row = eval_from_observation(face_decision='NO_FACE' if no_face else 'FACE_OK',
                fasnet_native_class=None if no_face else 'REAL',
                fasnet_real_score_avg=None if no_face else real,
                fasnet_spoof_score_combined=None if no_face else 1-real, fasnet_error=None)
            now = t0+i
            self.rec.window(t0)
            self.rec.evaluation(row, bbox=None if no_face else [i*20 if moving else 2, 2, 100, 100],
                perf_t=now, frame_seq=self.attempt.frame_seq, window_id=t0,
                facenet_diag=None if no_face else diag, identity_usable=not no_face,
                facenet_l2=distance, matched_id='person', gallery_distances={'person': distance})
            # Mutation after enqueue must not contaminate raw JPEG or brightness.
            frame[:] = 0
            decision = buf.add(perf_t=now, eval_row=row)
        self.assertIsNotNone(decision)
        _apply_pad_route(self.attempt, buf, decision.state, decision.median_real,
                         decision.n_valid, decision.n_frames)

    def finish(self):
        self.rec.finish(self.attempt.last_decision.value, self.attempt.last_reason)
        self.rec.close(timeout=10)
        path = Path(self.attempt.record_path)
        return (json.loads((path/'meta.json').read_text()), read_jsonl(path/'per_frame.jsonl'),
                read_jsonl(path/'events.jsonl'))

    def assert_baseline(self):
        evidence = self.finish()
        self.assertEqual(replay_attempt(*evidence, Variant()),
                         (self.attempt.last_decision.value, self.attempt.last_reason))
        return evidence

    def test_passive_baseline_raw_frames_and_fields(self):
        self.window()
        meta, frames, events = self.assert_baseline()
        self.assertEqual(self.attempt.last_decision.value, 'ACCEPT')
        self.assertTrue(meta['complete'])
        self.assertEqual(meta['labels']['condition'], 'dim')
        self.assertEqual(meta['frames_received'], 6)
        self.assertTrue(all(r['in_pad_window'] for r in frames))
        self.assertEqual(frames[0]['brightness_full'], 127.)
        self.assertEqual(frames[0]['facenet_l2'], 5.)
        self.assertEqual(frames[0]['gallery_distances'], {'person': 5.})
        self.assertEqual(float(cv2.imread(str(Path(self.attempt.record_path)/'frames/000000.jpg')).mean()), 127.)
        with (Path(self.attempt.record_path)/'frames.csv').open(newline='') as src:
            self.assertEqual([r['frame_idx'] for r in csv.DictReader(src)], [str(i) for i in range(6)])
        self.assertTrue({'window_open','window_close','decision','final_decision'} <= {e['event'] for e in events})

    def test_passive_spoof(self):
        self.window(real=.01)
        self.assert_baseline()
        self.assertEqual(self.attempt.last_reason, 'pad_spoof')

    def test_passive_uncertain(self):
        self.window(real=.97)
        self.assert_baseline()
        self.assertEqual(self.attempt.last_decision.value, 'DENY')

    def test_no_face_invalid(self):
        self.window(no_face=True)
        self.assert_baseline()

    def test_identity_unknown(self):
        self.window(distance=10.)
        self.assert_baseline()
        self.assertEqual(self.attempt.last_reason, 'unknown_identity')

    def test_continuity_is_recomputed(self):
        self.window(count=6)
        meta, frames, events = self.finish()
        for row in frames:
            row['facenet_diag']['crop_sha256_12'] = 'duplicate'
        self.assertEqual(replay_attempt(meta, frames, events, Variant()), ('DENY', 'identity_unavailable'))

    def test_random_c1_pass_fresh_post_window(self):
        self.attempt.auth_mode = 'random'
        self.window()
        self.assertEqual(self.attempt.last_decision.value, 'CHALLENGE1_REQUIRED')
        self.rec.event('c1_result', passed=True, fail_reason='NONE')
        self.attempt.post_challenge1 = True
        self.attempt.phase = E2EPhase.COLLECTING_POST_C1_PAD
        self.window(t0=110.)
        self.assert_baseline()

    def test_random_hard_deny_retained(self):
        self.attempt.auth_mode = 'random'
        self.window(real=.01)
        self.rec.event('c1_result', passed=True, fail_reason='NONE')
        self.attempt.post_challenge1 = True
        self.attempt.phase = E2EPhase.COLLECTING_POST_C1_PAD
        self.window(t0=110.)
        self.assert_baseline()
        self.assertEqual(self.attempt.last_reason, 'pre_c1_pad_spoof')

    def test_c1_failure_reuses_real_decision_function(self):
        self.attempt.auth_mode = 'random'
        self.window()
        self.rec.event('c1_result', passed=False, fail_reason='WRONG_DIRECTION')
        evidence = self.finish()
        self.assertEqual(replay_attempt(*evidence, Variant()), ('DENY','challenge1_failed:WRONG_DIRECTION'))

    def test_variant_can_relax_passive_threshold(self):
        self.window(real=.97)
        evidence = self.finish()
        self.assertEqual(replay_attempt(*evidence, Variant())[0], 'DENY')
        self.assertEqual(replay_attempt(*evidence, replace(Variant(), pad_real_min=.95))[0], 'ACCEPT')

    def test_shorter_window_changes_identity_continuity(self):
        self.window()
        evidence = self.finish()
        # First 3s has four evaluations: insufficient for existing continuity.
        self.assertEqual(replay_attempt(*evidence, replace(Variant(), window_s=3.)),
                         ('DENY','identity_unavailable'))

    def test_abandoned_window_not_marked_as_decision_evidence(self):
        self.rec.frame(np.zeros((4,4,3), np.uint8))
        self.rec.window(10.)
        self.rec.evaluation({'face_decision':'NO_FACE'}, window_id=10.)
        self.window()
        _, frames, _ = self.finish()
        self.assertFalse(frames[0]['in_pad_window'])
        self.assertTrue(all(r['in_pad_window'] for r in frames[1:]))

    def test_voice_only_recorded_c2(self):
        self.attempt.auth_mode = 'voice_only'
        self.window()
        self.rec.event('c2_sentence_issued', sentence_id=2, expected_identity='person')
        _finish_c2_attempt(self.attempt, C2Result(passed=True))
        self.assert_baseline()

    def test_voice_only_missing_c2_is_not_fabricated(self):
        self.attempt.auth_mode = 'voice_only'
        self.window()
        self.assertEqual(replay_attempt(*self.finish(), Variant()), ('not_evaluable_challenge_not_run', 'missing_recorded_c2'))

    def test_voice_unavailable(self):
        self.attempt.auth_mode = 'voice_only'
        self.window()
        self.rec.event('c2_sentence_issued', sentence_id=2, expected_identity='person')
        _finish_c2_attempt(self.attempt, C2Result(fail_reason='models_unavailable'))
        self.assert_baseline()

    def test_motion_and_face_gates(self):
        self.window(moving=True)
        evidence = self.finish()
        self.assertGreater(motion_percent(evidence[1]), 8.)
        self.assertEqual(replay_attempt(*evidence, replace(Variant(), motion_gate=True)), ('DENY','motion_gate'))
        self.assertEqual(replay_attempt(*evidence, replace(Variant(), min_face_gate=True), min_face_px=120),
                         ('DENY','min_face_px'))

    def test_incomplete_metadata_refuses_baseline(self):
        self.window()
        meta, frames, events = self.finish()
        meta['dropped_metadata_count'] = 1
        self.assertEqual(replay_attempt(meta, frames, events, Variant())[0], 'UNREPRODUCIBLE')

    def test_missing_frame_refuses_baseline(self):
        self.window()
        meta, frames, events = self.finish()
        self.assertEqual(replay_attempt(meta, frames[1:], events, Variant()),
                         ('UNREPRODUCIBLE', 'missing_window_evaluations'))

    def test_audio_saved_with_existing_writer(self):
        capture = VoiceCapture(audio=np.array([0., .5, -.5], dtype=np.float32))
        self.rec.audio(capture)
        self.finish()
        import wave
        with wave.open(str(Path(self.attempt.record_path)/'audio.wav')) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()),
                             (16000, 1, 2, 3))

    def test_c2_async_binding_preserves_evaluated_frame(self):
        self.attempt.phase = E2EPhase.CHALLENGE2_RUNNING
        self.rec.context['c2_sentence_id'] = 2
        self.rec.frame(np.full((10,10,3), 40, np.uint8))
        binding = self.rec.binding()
        self.rec.frame(np.full((10,10,3), 180, np.uint8))
        det = SimpleNamespace(faces=[SimpleNamespace(x1=1,y1=1,x2=9,y2=9)],
                              decision=SimpleNamespace(value='FACE_OK'))
        fas = SimpleNamespace(predicted_class=SimpleNamespace(value='REAL'), real_score_avg=.999,
                              spoof_score_combined=.001, error=None)
        match = SimpleNamespace(best_distance=5., best_identity_candidate='person', distances={'person':5.})
        self.rec.models(dict(detection=det, fasnet=fas, identity=match), binding, 100.)
        _, frames, _ = self.finish()
        self.assertEqual(frames[0]['frame_idx'], 0)
        self.assertEqual(frames[0]['brightness_full'], 40.)
        self.assertEqual(frames[0]['c2_sentence_id'], 2)
        self.assertEqual(frames[0]['fasnet_real_score_avg'], .999)

    def test_continuity_prefix_is_preserved(self):
        self.window()
        meta, frames, events = self.finish()
        # Earlier retained history with a different candidate must still trip
        # the live continuity identity-switch gate.
        opening = next(e for e in events if e['event']=='window_open')
        opening['continuity_prefix'] = [dict(frame_seq=0, l2=5., cand='other',
                                            crop_sha256_12='earlier')]
        self.assertEqual(replay_attempt(meta, frames, events, Variant()), ('DENY','identity_unavailable'))

    def test_reset_creates_separate_directory(self):
        self.window()
        first = self.attempt.session_id
        _reset_attempt(self.attempt, FrozenPadWindowBuffer())
        self.window(t0=120.)
        self.finish()
        self.assertTrue((self.root/'records'/first/'meta.json').is_file())
        self.assertNotEqual(first, self.attempt.session_id)

    def test_cli_evaluator_and_summary(self):
        self.window()
        self.finish()
        session = build_session_attempt_record(self.attempt, mode='passive', interaction_mode='generic',
            labels=self.labels, final_decision=self.attempt.last_decision.value, reason=self.attempt.last_reason)
        sessions = self.root/'sessions.jsonl'
        sessions.write_text(json.dumps(session)+'\n')
        grid = self.root/'grid.json'
        grid.write_text('{}')
        out = self.root/'results'
        self.assertEqual(main([str(self.root/'records'), '--sessions', str(sessions), '--grid', str(grid),
                               '--output-dir', str(out)]), 0)
        with (out/'summary.csv').open(newline='') as src:
            row = next(csv.DictReader(src))
        self.assertEqual(row['N'], '1')
        self.assertEqual(row['genuine_rejection_rate'], '0.0')
        self.assertEqual(session['record_path'], self.attempt.record_path)

    def test_mismatch_and_unevaluable_denominators_reported(self):
        self.window()
        self.finish()
        sid = self.attempt.session_id
        sessions = {sid: dict(final_decision='DENY', reason='wrong', labels={'attack_type':'none'})}
        rows, summary = evaluate([Path(self.attempt.record_path)], sessions, [Variant()])
        self.assertEqual(rows[0]['baseline_check'], 'MISMATCH')
        meta_path = Path(self.attempt.record_path)/'meta.json'
        meta = json.loads(meta_path.read_text())
        meta['complete'] = False
        meta_path.write_text(json.dumps(meta))
        _, summary = evaluate([Path(self.attempt.record_path)], sessions, [Variant()])
        self.assertEqual(summary[0]['N'], 1)
        self.assertEqual(summary[0]['evaluable_N'], 0)
        self.assertEqual(summary[0]['unreproducible'], 1)
        self.assertIsNone(summary[0]['genuine_rejection_rate'])


class ObserverIsolationTests(unittest.TestCase):
    def test_actual_runner_observer_hooks_with_fake_camera(self):
        # Reuse the established runner smoke harness (no hardware/models/HUD).
        # Its accelerated buffer closes by count, so duration replay is tested
        # separately with timestamped fixtures above.
        import live_research_e2e_auth as runner
        from test_research_e2e import SessionLoopSmokeTests
        original_run = runner.run_session
        class Reader(SessionLoopSmokeTests._FrameReader):
            def __init__(self, *args, observer, **kwargs):
                super().__init__(*args, **kwargs)
                self.observer = observer
            def read(self):
                result = super().read()
                observer_call(self.observer, 'frame', result[1])
                return result
        with tempfile.TemporaryDirectory() as tmp:
            def run(args, interrupt, *extra):
                args.record_dir = Path(tmp)
                args.mode = 'passive'
                return original_run(args, interrupt, *extra)
            case = SessionLoopSmokeTests('test_real_match_accepts_without_challenge1')
            with patch.object(runner, 'run_session', side_effect=run), \
                 patch.object(runner, 'RecordingFrameReader', Reader):
                try:
                    case.setUp()
                    case.test_real_match_accepts_without_challenge1()
                finally:
                    case.doCleanups()
            paths = list(Path(tmp).glob('*/meta.json'))
            self.assertEqual(len(paths), 1)
            frames = read_jsonl(paths[0].parent/'per_frame.jsonl')
            windows = [e for e in read_jsonl(paths[0].parent/'events.jsonl') if e['event']=='window_close']
            self.assertEqual(len(windows), 1)
            self.assertEqual(windows[0]['decision'], 'ACCEPT')
            self.assertEqual(len(frames), windows[0]['n_frames'])
            self.assertTrue(all(r['in_pad_window'] for r in frames))
            self.assertTrue(all(r['identity_usable'] for r in frames))

    def test_disabled_no_record_path_and_cli_labels(self):
        args = build_arg_parser().parse_args(['--condition', 'noise', '--attack-type', 'deepfake_screen'])
        self.assertIsNone(args.record_dir)
        self.assertEqual(labels_from_args(args).condition, 'noise')
        row = build_session_attempt_record(AttemptState(), mode='passive', interaction_mode='generic',
            labels=SessionResearchLabels(), final_decision='DENY', reason='test')
        self.assertEqual(row['record_path'], '')
        self.assertIn('control_wrong_sentence', ATTACK_TYPES)

    def test_camera_reader_type_preserved(self):
        self.assertTrue(issubclass(RecordingFrameReader, LatestFrameReader))
        with patch.object(LatestFrameReader, '__init__', return_value=None), \
             patch.object(LatestFrameReader, 'read', return_value=(True, np.zeros((2,2,3), np.uint8), 9)):
            observer = SimpleNamespace(frame=lambda frame: None)
            reader = RecordingFrameReader(None, observer=observer)
            result = reader.read()
            self.assertEqual(result[2], 9)

    def test_same_sequence_recorded_once(self):
        seen = []
        observer = SimpleNamespace(frame=lambda frame: seen.append(frame))
        frame = np.zeros((2, 2, 3), np.uint8)
        results = iter([(True, frame, 5), (True, frame, 5), (True, frame, 6), (True, frame, 6)])
        with patch.object(LatestFrameReader, '__init__', return_value=None), \
             patch.object(LatestFrameReader, 'read', side_effect=lambda: next(results)):
            reader = RecordingFrameReader(None, observer=observer)
            for _ in range(4):
                self.assertEqual(reader.read()[0], True)
        self.assertEqual(len(seen), 2)

    def test_observer_exceptions_never_escape(self):
        observer = SimpleNamespace(frame=lambda *_: (_ for _ in ()).throw(OSError('disk')))
        self.assertIsNone(observer_call(observer, 'frame', None))

    def test_queue_overload_drops_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = SimpleNamespace(session_id='a', attempt_id='b', auth_mode='passive', phase='COLLECTING_PAD')
            entered, release = threading.Event(), threading.Event()
            original = cv2.imwrite
            def slow_write(*args):
                entered.set()
                release.wait(5)
                return original(*args)
            with patch('research_recording.cv2.imwrite', side_effect=slow_write):
                rec = AttemptRecorder(tmp, attempt, labels=SessionResearchLabels(), thresholds={},
                                      camera_source='synthetic', image_queue_size=1)
                rec.frame(np.zeros((4,4,3), np.uint8))
                self.assertTrue(entered.wait(5))
                for _ in range(10):
                    rec.frame(np.zeros((4,4,3), np.uint8))
                self.assertGreater(rec.current['dropped_frame_count'], 0)
                release.set()
                rec.finish('DENY','test')
                rec.close(10)
                self.assertFalse(rec.worker.is_alive())

    def test_codec_failure_disables_recording(self):
        with tempfile.TemporaryDirectory() as tmp, patch('research_recording.cv2.imwrite', return_value=False):
            attempt = SimpleNamespace(session_id='a', attempt_id='b', auth_mode='passive', phase='COLLECTING_PAD')
            rec = AttemptRecorder(tmp, attempt, labels=SessionResearchLabels(), thresholds={}, camera_source='synthetic')
            rec.frame(np.zeros((4,4,3), np.uint8))
            rec.close(10)
            self.assertTrue(rec.disabled)
            rec.frame(np.zeros((4,4,3), np.uint8))

    def test_existing_attempt_directory_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'a'
            path.mkdir()
            marker = path/'meta.json'
            marker.write_text('unchanged')
            attempt = SimpleNamespace(session_id='a', attempt_id='b', auth_mode='passive', phase='COLLECTING_PAD')
            rec = AttemptRecorder(tmp, attempt, labels=SessionResearchLabels(), thresholds={}, camera_source='synthetic')
            rec.frame(np.zeros((4,4,3), np.uint8))
            rec.close(10)
            self.assertTrue(rec.disabled)
            self.assertEqual(marker.read_text(), 'unchanged')

    def test_gallery_path_refused(self):
        with self.assertRaises(ValueError):
            AttemptRecorder(Path(__file__).parent/'data'/'recordings', None,
                            labels=SessionResearchLabels(), thresholds={}, camera_source='synthetic')


class VariantMathTests(unittest.TestCase):
    def test_grid_and_baseline(self):
        self.assertEqual(len(variants_from_grid(DEFAULT_GRID)), 350)
        self.assertEqual(variants_from_grid({}), [Variant()])
        with self.assertRaises(ValueError):
            variants_from_grid({'window_s': [0]})

    def test_window_boundary_includes_crossing_sample(self):
        rows = [{'perf_t': x} for x in (10., 11., 12., 13.2, 15.1)]
        self.assertEqual(len(first_window(rows, 10., 3.)), 4)
        self.assertEqual(len(first_window(rows, 10., 5.)), 5)
        self.assertIsNone(first_window(rows[:2], 10., 3.))

    def test_aggregations(self):
        rows = [eval_from_observation(face_decision='FACE_OK', fasnet_native_class='REAL',
            fasnet_real_score_avg=x, fasnet_spoof_score_combined=1-x, fasnet_error=None)
            for x in (.6, .7, 1., 1., 1., 1.)]
        self.assertEqual(pad_state(rows, Variant(), {}), 'REAL')
        self.assertEqual(pad_state(rows, replace(Variant(), aggregation='mean'), {}), 'UNCERTAIN')
        self.assertEqual(pad_state(rows, replace(Variant(), aggregation='p25'), {}), 'UNCERTAIN')

    def test_wilson_known_bounds(self):
        self.assertEqual(wilson(0, 0), (None, None))
        low, high = wilson(0, 10)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, .2775328, places=6)

    def test_simple_preset_and_dimension_validation(self):
        grid = dict(DEFAULT_GRID, **{k: [v] for k, v in PRESETS['simple_baseline'].items()})
        variants = variants_from_grid(grid, 'simple_baseline')
        self.assertEqual(len(variants), 176)
        self.assertEqual(variants[0], Variant())
        self.assertEqual(len({v.name for v in variants}), len(variants))
        self.assertTrue(all(v.continuity == 'off' and v.identity_mode == 'binary'
                            and v.pad_mode == 'binary' and v.identity_reducer == 'median'
                            for v in variants[1:]))
        for key in ('identity_reducer', 'continuity', 'identity_mode', 'pad_mode'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                variants_from_grid({key: ['invalid']})
        with self.assertRaises(ValueError):
            variants_from_grid({'continuity': ['on']}, 'simple_baseline')
        self.assertEqual(len(variants_from_grid({'identity_mode': ['binary'],
                                                'l2_match': [10.]})), 2)

    @staticmethod
    def identity_rows(distances):
        return [dict(identity_usable=True, frame_seq=i,
                     facenet_diag=dict(l2=d, cand='person', frame_seq=i,
                                       crop_sha256_12=str(i)))
                for i, d in enumerate(distances)]

    def test_identity_reducers_and_strict_binary_boundary(self):
        meta = {'thresholds': {'identity_window_agg': 'min'}}
        rows = self.identity_rows([6., 8., 10.])
        base = replace(Variant(), continuity='off')
        for reducer, expected in [('recorded', 'MATCH'), ('min', 'MATCH'), ('median', 'UNCERTAIN')]:
            summary, _ = identity_summary(rows, replace(base, identity_reducer=reducer), meta)
            self.assertEqual(summary.state.value, expected)
        for distance, expected in [(6.999, 'MATCH'), (7., 'UNKNOWN'), (8., 'UNKNOWN')]:
            summary, _ = identity_summary(self.identity_rows([distance]),
                                         replace(base, identity_mode='binary'), meta)
            self.assertEqual(summary.state.value, expected)
            self.assertEqual(summary.threshold, 7.)

    def test_continuity_off_skips_every_gate_and_history(self):
        meta = {'thresholds': {}}
        cases = [self.identity_rows([5.]), self.identity_rows([5.] * 5),
                 self.identity_rows([5.] * 5), self.identity_rows([5., 5., 5., 10., 10.]),
                 self.identity_rows([5.] * 5)]
        for row in cases[1]:
            row['facenet_diag']['crop_sha256_12'] = 'duplicate'
        cases[2][0]['facenet_diag']['cand'] = 'other'
        cases[4].append(dict(identity_usable=False, frame_seq=100))
        for rows in cases:
            with self.subTest(rows=rows):
                on, _ = identity_summary(rows, Variant(), meta)
                off, _ = identity_summary(rows, replace(Variant(), continuity='off'), meta)
                self.assertEqual(on.state.value, 'UNAVAILABLE')
                self.assertEqual(off.state.value, 'MATCH')
        summary, _ = identity_summary(self.identity_rows([10.]),
            replace(Variant(), continuity='off', identity_reducer='min'), meta,
            {'identity_prefix': [(1., 'old')], 'continuity_prefix': []})
        self.assertEqual(summary.state.value, 'UNKNOWN')

    def test_unusable_embeddings_are_never_recovered(self):
        rows = self.identity_rows([1., 2., 3.])
        for row, reason in zip(rows, ('norm_floor', 'pose_gate', 'low_norm_gallery')):
            row.update(identity_usable=False, exclusion_reason=reason)
        rows.append(dict(identity_usable=True, facenet_diag=None, frame_seq=4))
        summary, _ = identity_summary(rows, Variant(**PRESETS['simple_baseline']), {'thresholds': {}})
        self.assertEqual(summary.state.value, 'UNAVAILABLE')
        self.assertEqual(summary.n_facenet_ok, 0)

    def test_binary_pad_uses_median_and_ignores_spoof_band(self):
        def rows(values, spoof):
            return [eval_from_observation(face_decision='FACE_OK', fasnet_native_class='REAL',
                    fasnet_real_score_avg=x, fasnet_spoof_score_combined=spoof, fasnet_error=None)
                    for x in values]
        for aggregation in ('median', 'mean', 'p25'):
            v = replace(Variant(), pad_mode='binary', pad_real_min=.95, aggregation=aggregation)
            self.assertEqual(pad_state(rows([.1, .95, .95, .95, .95], 1.), v, {}), 'REAL')
            self.assertEqual(pad_state(rows([.949] * 5, 0.), v, {}), 'SPOOF')
            self.assertEqual(pad_state(rows([1.], 0.), v, {}), 'INVALID')


if __name__ == '__main__':
    unittest.main()
