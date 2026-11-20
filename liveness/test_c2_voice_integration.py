"""C2 cascade, persistence, telemetry and UI timing without real devices."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from attempt_logger import AttemptLogger, COLUMNS, record_from_attempt
from attempt_telemetry import AttemptTelemetry
from c2_voice import C2Result, FaceObservation, Sentence, AudioRecorder, C2_LOG_DEFAULTS
from c2_voice_runtime import C2VoiceRuntime
from evaluate_sessions import compute_condition_metrics, metrics_to_csv_rows
from facenet_identity import load_enrollments
from live_enrollment import save_live_identity_embeddings
from live_research_e2e_auth import (AttemptState, _apply_pad_route, _finish_c2_attempt,
                                    _init_attempt_session, parse_research_auth_mode,
                                    _plan_c1_instructions_for_attempt)
from research_e2e_decision import (REASON_CASCADE_C1_REQUIRED, E2EDecision, E2EPhase, apply_always_challenge1_route,
                                  apply_passive_mode_route, apply_random_cascade_route,
                                  route_after_pad_window, route_after_challenge1,
                                  route_after_challenge2, summarize_identity)
from research_e2e_pad import FrozenPadWindowBuffer
from session_research_log import (SESSION_RECORD_KEYS, SessionJsonlLogger,
                                  SessionResearchLabels, build_session_attempt_record,
                                  validate_attack_type)
import run_protocol
from test_c2_voice import capture, gallery, vector


class CascadeTests(unittest.TestCase):
    def test_pre_c1_matrix_all_three_systems_and_fixed(self):
        for mode in ('passive', 'random', 'random_voice', 'fixed'):
            for pad in ('REAL', 'UNCERTAIN', 'SPOOF'):
                for l2 in (6, 8, 9):
                    with self.subTest(mode=mode, pad=pad, l2=l2):
                        identity = summarize_identity([(l2, 'seif')])
                        route = route_after_pad_window(pad_state=pad, identity=identity)
                        if mode == 'passive':
                            route = apply_passive_mode_route(route)
                        elif mode == 'fixed':
                            route = apply_always_challenge1_route(route, post_challenge1=False)
                        else:
                            route = apply_random_cascade_route(route, mode=mode, identity=identity,
                                                               expected_identity=None, post_challenge1=False)
                        reject = pad == 'SPOOF' or l2 >= 9
                        confident = pad == 'REAL' and l2 < 7
                        expected = ('DENY' if reject else 'ACCEPT' if confident and mode == 'passive'
                                    else 'DENY' if mode == 'passive' else 'CHALLENGE1_REQUIRED')
                        self.assertEqual(route.decision.value, expected)
                        if confident and mode in ('random', 'random_voice'):
                            self.assertEqual(route.reason, REASON_CASCADE_C1_REQUIRED)
            # The live PAD window represents NO_FACE as INVALID.
            identity = summarize_identity([])
            for retry_count in (0, 2):
                route = route_after_pad_window(pad_state='INVALID', identity=identity,
                                               invalid_retry_count=retry_count)
                if mode == 'passive':
                    self.assertEqual(apply_passive_mode_route(route).reason,
                                     'no_face' if retry_count == 0 else 'pad_invalid_retries_exhausted')
                elif mode == 'fixed':
                    self.assertIs(apply_always_challenge1_route(route, post_challenge1=False), route)
                else:
                    self.assertIs(apply_random_cascade_route(
                        route, mode=mode, identity=identity, expected_identity=None,
                        post_challenge1=False), route)
                self.assertEqual(route.decision.value, 'RETRY' if retry_count == 0 else 'DENY')

    def test_cascades_never_accept_before_c1(self):
        for mode in ('random', 'random_voice'):
            for pad in ('REAL', 'UNCERTAIN', 'SPOOF', 'INVALID', 'ERROR'):
                for distances in ([], [(6, 'seif')], [(8, 'seif')], [(9, 'seif')]):
                    with self.subTest(mode=mode, pad=pad, distances=distances):
                        identity = summarize_identity(distances)
                        route = route_after_pad_window(pad_state=pad, identity=identity)
                        route = apply_random_cascade_route(
                            route, mode=mode, identity=identity, expected_identity=None,
                            post_challenge1=False)
                        self.assertNotEqual(route.decision, E2EDecision.ACCEPT)

    def test_post_c1_matrix_and_fixed_fusion_preserved(self):
        for mode in ('random', 'random_voice', 'fixed'):
            for pad in ('REAL', 'UNCERTAIN', 'SPOOF'):
                for l2 in (6, 8, 9):
                    with self.subTest(mode=mode, pad=pad, l2=l2):
                        identity = summarize_identity([(l2, 'seif')])
                        route = route_after_pad_window(pad_state=pad, identity=identity, post_challenge1=True)
                        route = apply_random_cascade_route(route, mode=mode, identity=identity,
                                                           expected_identity='seif', post_challenge1=True)
                        reject = pad == 'SPOOF' or l2 >= 9
                        confident = pad == 'REAL' and l2 < 7
                        expected = ('DENY' if reject else 'ACCEPT' if confident or mode == 'fixed'
                                    else 'DENY' if mode == 'random' else 'CHALLENGE2_REQUIRED')
                        self.assertEqual(route.decision.value, expected)
                        if not reject and not confident and mode != 'fixed':
                            self.assertEqual(route.reason, 'post_c1_still_uncertain')

    def test_same_person_required_before_voice(self):
        for expected in ('other', None):
            identity = summarize_identity([(8, 'seif')])
            route = route_after_pad_window(pad_state='UNCERTAIN', identity=identity, post_challenge1=True)
            route = apply_random_cascade_route(route, mode='random_voice', identity=identity,
                                               expected_identity=expected, post_challenge1=True)
            self.assertEqual(route.decision, E2EDecision.DENY)
            self.assertEqual(route.reason, 'identity_changed_after_c1')

    def test_c1_failure_never_reaches_c2(self):
        route = route_after_challenge1(succeeded_gesture=False, fail_reason='WRONG_DIRECTION')
        self.assertEqual(route.phase, E2EPhase.DENY)

    def test_actual_runner_cascade_and_trigger_reasons(self):
        for mode, post, l2, pad, expected in (
                ('random', False, 6, 'REAL', 'CHALLENGE1_REQUIRED'),
                ('random_voice', False, 6, 'REAL', 'CHALLENGE1_REQUIRED'),
                ('random_voice', False, 6, 'UNCERTAIN', 'CHALLENGE1_REQUIRED'),
                ('random', True, 8, 'REAL', 'DENY'),
                ('random_voice', True, 8, 'REAL', 'CHALLENGE2_REQUIRED'),
                ('random_voice', True, 6, 'REAL', 'ACCEPT')):
            with self.subTest(mode=mode, post=post, l2=l2, pad=pad):
                attempt = AttemptState(auth_mode=mode, post_challenge1=post, expected_identity='seif',
                                       c1_always=True, distances_in_window=[(l2, 'seif')] * 5)
                _init_attempt_session(attempt)
                with patch('live_research_e2e_auth.assess_facenet_continuity', return_value=SimpleNamespace(ok=True)), redirect_stdout(io.StringIO()):
                    _apply_pad_route(attempt, FrozenPadWindowBuffer(), pad, .98, 5, 5)
                self.assertEqual(attempt.last_decision.value, expected)
                if expected == 'CHALLENGE2_REQUIRED':
                    self.assertEqual(attempt.c2_trigger_reasons, ['identity_uncertain'])
                if expected == 'CHALLENGE1_REQUIRED':
                    reason = REASON_CASCADE_C1_REQUIRED if pad == 'REAL' else 'pad_uncertain'
                    self.assertEqual(attempt.c1_trigger_reasons, [reason])
                    if pad == 'REAL':
                        row = build_session_attempt_record(
                            attempt, mode=mode, interaction_mode='generic',
                            labels=SessionResearchLabels(), final_decision='DENY', reason='wrong_words')
                        csv_record = record_from_attempt(attempt, mode=mode, c1_steps=1)
                        self.assertEqual(json.loads(csv_record.c1_trigger_reasons), [reason])
                        self.assertEqual(row['c1_trigger_reasons'], [reason])
                        metrics = compute_condition_metrics([row, {'final_decision': 'ACCEPT'}])
                        self.assertEqual(metrics['c1_trigger_counts'], {reason: 1})
                        self.assertTrue(any(r['metric'] == 'c1_trigger_count' and r['subgroup'] == reason
                                            for r in metrics_to_csv_rows(mode, metrics)))

    def test_mode_parser_and_random_plan_without_always_flag(self):
        for mode in ('random', 'random_voice'):
            self.assertEqual(parse_research_auth_mode(mode), (mode, False, False))
            attempt = AttemptState(auth_mode=mode, c1_always=False)
            _init_attempt_session(attempt)
            _plan_c1_instructions_for_attempt(attempt)
            self.assertIsNotNone(attempt.c1_planned_instructions)
        self.assertEqual(parse_research_auth_mode('fixed'), ('fixed', True, False))

    def test_c2_pass_fail_unavailable_and_session_reset(self):
        for passed, reason in ((True, ''), (False, 'wrong_words'), (False, 'no_voice_enrollment')):
            attempt = AttemptState(auth_mode='random_voice')
            _init_attempt_session(attempt)
            with redirect_stdout(io.StringIO()):
                _finish_c2_attempt(attempt, C2Result(passed=passed, fail_reason=reason))
            self.assertEqual(attempt.last_decision.value, 'ACCEPT' if passed else 'DENY')
            self.assertEqual(attempt.c2_fields['c2_decision'], 'ACCEPT' if passed else 'DENY')
            if reason == 'no_voice_enrollment':
                self.assertEqual(attempt.phase, E2EPhase.CHALLENGE2_BLOCKED)
                self.assertEqual(attempt.challenge2_status, 'CHALLENGE2_UNAVAILABLE')
            _init_attempt_session(attempt)
            self.assertEqual(attempt.c2_fields, {})
            self.assertEqual(attempt.c2_used_sentence_ids, set())


class PersistenceAndLogTests(unittest.TestCase):
    def test_enrollment_flow_never_saves_faces_when_voice_fails(self):
        from live_enrollment import LiveEnrollmentCapture, run_live_enroll_loop
        from test_live_enroll_integration import _fake_det, _real_fas
        for voice_ok in (False, True):
            with self.subTest(voice_ok=voice_ok), tempfile.TemporaryDirectory() as directory:
                session = LiveEnrollmentCapture('seif')
                session.embeddings = [(vector() * 8).tolist()] * 15
                session.yaws = [0.] * 15
                session.phase = 'right'
                session.turned = {'left': [(vector() * 8).tolist()] * 5, 'right': [(vector() * 8).tolist()] * 5}
                session.turned_yaws = {'left': [.2] * 5, 'right': [-.2] * 5}
                session.try_add_frame = MagicMock(return_value=False)
                cap, detector, fasnet, facenet = (MagicMock() for _ in range(4))
                cap.read.return_value = (True, np.ones((120,160,3), np.uint8))
                detector.detect.return_value = _fake_det()
                fasnet.analyze_full_frame.return_value = _real_fas()
                class Speech:
                    def __init__(self, **kwargs):
                        self.start = kwargs['on_playback_start']
                    def say(self, text): self.start(text)
                    def say_and_wait(self, text): pass
                    def flush(self): pass
                    def shutdown(self, **kwargs): pass
                    def idle(self): return True
                voice = gallery()['identities']['seif']
                with patch('live_enrollment.LiveEnrollmentCapture', return_value=session), \
                     patch('live_enrollment.EnrollSpeechSequencer', Speech), \
                     patch('live_enrollment.save_live_identity_embeddings') as save, \
                     patch('live_enrollment.append_enrollment_log'), \
                     patch('live_enrollment.purge_laptop_speech'), redirect_stdout(io.StringIO()):
                    ok, reason = run_live_enroll_loop(cap=cap, window='test', detector=detector,
                                                      fasnet=fasnet, facenet=facenet, identity='seif',
                                                      live_path=Path(directory)/'gallery.json', poll_key=lambda _: -1,
                                                      interrupt_check=lambda: False, min_interval_s=0,
                                                      voice_enroll=lambda _: (voice, '') if voice_ok else (None, 'wrong_words'))
                self.assertEqual(ok, voice_ok)
                if voice_ok:
                    self.assertEqual(save.call_args.kwargs['voice_data'], voice)
                else:
                    save.assert_not_called()
                    self.assertEqual(reason, 'voice_enrollment_failed:wrong_words')

    def test_voice_centroid_round_trip_next_to_face_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gallery.json'
            voice = gallery()['identities']['seif']
            with patch('live_enrollment.LIVE_ENROLL_TARGET_COUNT', 1):
                save_live_identity_embeddings('seif', [vector().tolist()], path=path, voice_data=voice)
            record = load_enrollments(path)['identities']['seif']
            self.assertEqual(record['voice_centroid'], voice['voice_centroid'])
            self.assertEqual(len(record['embeddings']), 1)

    def test_invalid_voice_never_saves_partial_face_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gallery.json'
            with patch('live_enrollment.LIVE_ENROLL_TARGET_COUNT', 1), self.assertRaises(ValueError):
                save_live_identity_embeddings('seif', [vector().tolist()], path=path, voice_data={})
            self.assertFalse(path.exists())

    def test_csv_jsonl_and_telemetry_receive_identical_c2_fields_once(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = AttemptState(auth_mode='random_voice')
            _init_attempt_session(attempt)
            attempt.session_logger = SessionJsonlLogger(Path(directory), interaction_mode='generic', labels=SessionResearchLabels())
            tele = AttemptTelemetry(mode='random_voice', logger=AttemptLogger(directory))
            attempt.telemetry = tele
            tele.start(attempt)
            result = C2Result(passed=True, sentence_id=1, sentence='Test sentence.', asr_text='Test sentence.',
                              speaker_score=.8, lipsync_score=.7, speech_ms=1800, timings_ms={'total': 2300})
            with redirect_stdout(io.StringIO()):
                _finish_c2_attempt(attempt, result)
            tele.ensure_finished(attempt)
            # Session JSONL is intentionally deferred by the runner until reset/shutdown.
            from live_research_e2e_auth import _flush_session_jsonl
            _flush_session_jsonl(attempt, final_decision='ACCEPT', reason='challenge2_passed')
            import csv
            with next(Path(directory).glob('attempts_*.csv')).open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            raw = json.loads(next(Path(directory).glob('sessions_*.jsonl')).read_text())
            self.assertEqual(set(raw), set(SESSION_RECORD_KEYS))
            self.assertTrue(set(C2_LOG_DEFAULTS).issubset(COLUMNS))
            self.assertEqual(raw['c2_sentence'], rows[0]['c2_sentence'])
            self.assertEqual(raw['c2_speaker_score'], float(rows[0]['c2_speaker_score']))
            self.assertEqual(raw['c2_timings_ms'], json.loads(rows[0]['c2_timings_ms']))

    def test_evaluator_c2_and_attack_groups(self):
        for label in ('photo_live_reader', 'replay_voice'):
            self.assertEqual(validate_attack_type(label), label)
        rows = [{'final_decision': 'DENY', 'labels': {'attack_type': 'photo_live_reader'},
                 **C2Result(fail_reason='wrong_speaker', speaker_score=.2).log_fields()},
                {'final_decision': 'ACCEPT', 'labels': {'attack_type': 'none'},
                 **C2Result(passed=True, speaker_score=.9, timings_ms={'asr': 200}).log_fields()}]
        metrics = compute_condition_metrics(rows)
        self.assertEqual(metrics['c2']['n_triggered'], 2)
        self.assertEqual(metrics['c2']['pass_rate']['rate'], .5)
        self.assertEqual(metrics['apcer']['photo_live_reader']['rate'], 0)
        self.assertTrue(any(r['metric'] == 'c2_speaker_score_mean' for r in metrics_to_csv_rows('random_voice', metrics)))
        self.assertEqual(run_protocol.MODES, ('passive', 'random', 'random_voice'))


class AudioAndRuntimeTests(unittest.TestCase):
    def test_vad_end_point_and_timeout_without_device(self):
        recorder = AudioRecorder()
        recorder.offset = 99
        recorder.vad = SimpleNamespace(is_speech=lambda data, rate: len(recorder.chunks) <= 60)
        data = np.ones((480, 1), dtype=np.int16)
        for i in range(100):
            recorder._callback(data, 480, SimpleNamespace(inputBufferAdcTime=1 + .03 * i), False)
        self.assertTrue(recorder.done.is_set())
        self.assertTrue(recorder.ended_by_silence)
        self.assertEqual(recorder.speech_ms, 1800)
        audio, times = recorder.samples()
        self.assertEqual(len(audio), len(times))
        self.assertTrue(np.all(np.diff(times) > 0))
        silent = AudioRecorder()
        silent.vad = SimpleNamespace(is_speech=lambda *_: False)
        for i in range(270):
            silent._callback(data, 480, SimpleNamespace(inputBufferAdcTime=1 + .03 * i), False)
        self.assertTrue(silent.done.is_set())
        self.assertFalse(silent.ended_by_silence)

    def test_audio_overflow_fails_closed(self):
        recorder = AudioRecorder()
        recorder._callback(np.ones((480,1), dtype=np.int16), 480, SimpleNamespace(inputBufferAdcTime=1), 'input overflow')
        self.assertTrue(recorder.done.is_set())
        self.assertIn('input overflow', recorder.error)

    def run_runtime(self, *, bad_face=False):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True)
        runtime._engine = MagicMock()
        flags = {'tts_done': False, 'capture_called': False, 'sequence': 0}
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        def read():
            flags['sequence'] += 1
            return True, frame, flags['sequence']
        cap.read.side_effect = read
        def speak(text, blocking):
            self.assertEqual(text, 'Test sentence.')
            self.assertTrue(blocking)
            flags['tts_done'] = True
        def record(**kwargs):
            self.assertTrue(flags['tts_done'])
            self.assertGreaterEqual(kwargs['response_open_t'], kwargs['issued_t'])
            flags['capture_called'] = True
            return capture()
        def observe(image, stamp):
            return FaceObservation(stamp, 1, .98, .02, 'friend' if bad_face else 'seif', 7.5, .1)
        with patch('c2_voice_runtime.speak_laptop_only', side_effect=speak), \
             patch('c2_voice_runtime.purge_laptop_speech'), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
             patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
             patch('c2_voice_runtime.FaceVerifier', return_value=observe), \
             patch('c2_voice_runtime.capture_response', side_effect=record), \
             patch('c2_voice_runtime.analyze_response', return_value=(C2Result(passed=True), vector())), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                                              gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                                              detector=None, fasnet=None, facenet=None,
                                              poll_key=lambda _: -1, stop_check=lambda: False)
        return result, flags

    def test_mic_window_only_after_full_sentence_tts_finishes(self):
        result, flags = self.run_runtime()
        self.assertTrue(result.passed)
        self.assertTrue(flags['capture_called'])

    def test_identity_change_vetoes_c2_during_tts_or_analysis(self):
        result, _ = self.run_runtime(bad_face=True)
        self.assertFalse(result.passed)
        self.assertEqual(result.fail_reason, 'identity_mismatch')

    def test_no_voice_enrollment_does_not_start_models_tts_or_mic(self):
        runtime = C2VoiceRuntime(assets=Path('.'))
        with patch.object(runtime, 'engine') as engine:
            result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                                              gallery={'identities': {'seif': {'embeddings': [[1]]}}},
                                              enrollment_index={}, cap=None, window='test', detector=None,
                                              fasnet=None, facenet=None, poll_key=None, stop_check=lambda: False)
        self.assertEqual(result.fail_reason, 'no_voice_enrollment')
        engine.assert_not_called()


if __name__ == '__main__':
    unittest.main()
