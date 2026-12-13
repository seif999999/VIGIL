"""C2 cascade, persistence, telemetry and UI timing without real devices."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import threading
import wave
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from attempt_logger import AttemptLogger, COLUMNS, record_from_attempt
from attempt_telemetry import AttemptTelemetry
from c2_voice import (CONFIG, C2Result, FaceObservation, Sentence, AudioRecorder, C2_LOG_DEFAULTS,
                      collect_voice_enrollment, voice_centroid)
from c2_voice_runtime import C2VoiceRuntime

_EXPECTED_C2_READ_INSTRUCTION = (
    "Find the sentence on the left side of the screen. When Speak now appears on the screen, read it out loud."
)
_EXPECTED_ENROLLMENT_TTS_RETRY = (
    "Find the sentence on the left side of the screen. When Speak now appears on the screen, repeat it out loud."
)
from evaluate_sessions import compute_condition_metrics, metrics_to_csv_rows
from facenet_identity import load_enrollments
from live_enrollment import save_live_identity_embeddings
from live_research_e2e_auth import (AttemptState, _apply_pad_route, _finish_c2_attempt,
                                    _init_attempt_session, parse_research_auth_mode,
                                    _plan_c1_instructions_for_attempt)
from research_e2e_decision import (REASON_CASCADE_C1_REQUIRED, REASON_PRE_C1_HARD_DENY_C1,
                                  REASON_VOICE_ONLY_REQUIRED,
                                  E2EDecision, E2EPhase, apply_always_challenge1_route,
                                  apply_passive_mode_route, apply_pre_c1_hard_deny_post_c1,
                                  apply_random_cascade_route,
                                  route_after_pad_window, route_after_challenge1,
                                  route_after_challenge2, summarize_identity)
from research_e2e_pad import FrozenPadWindowBuffer
from session_research_log import (SESSION_RECORD_KEYS, SessionJsonlLogger,
                                  SessionResearchLabels, build_session_attempt_record,
                                  validate_attack_type)
import run_protocol
from test_c2_voice import capture, gallery, pcm16_grid_float, vector

class CascadeTests(unittest.TestCase):
    def test_startup_warms_voice_only_for_s3_login_with_voice_enrollment(self):
        import live_research_e2e_auth as runner

        cases = (
            ('random_voice', False, gallery(), True),
            ('random_voice', False, {'identities': {'seif': {}}}, False),
            ('random_voice', True, gallery(), False),
            ('voice_only', False, gallery(), True),
            ('passive', False, gallery(), False),
            ('random', False, gallery(), False),
            ('fixed', False, gallery(), False),
        )
        for mode, enrollment_only, enrolled, expected in cases:
            with self.subTest(mode=mode, enrollment_only=enrollment_only, expected=expected):
                args = runner.build_arg_parser().parse_args(['--mode', mode, '--no-tts'])
                args.enrollment_only = enrollment_only
                with (
                    patch.object(runner, 'create_scrfd_detector'),
                    patch.object(runner, 'FriendAuthPipeline'),
                    patch.object(runner, 'load_live_enrollments', return_value=enrolled),
                    patch.object(runner, 'identity_embedding_count', return_value=1),
                    patch.object(runner, 'C2VoiceRuntime') as runtime,
                    patch.object(runner, 'prewarm_tts', side_effect=RuntimeError('startup boundary')),
                    redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaisesRegex(RuntimeError, 'startup boundary'):
                        args.pad_backend = 'fasnet'  # legacy fake-model runner path
                        runner.run_session(args, runner.InterruptFlag())
                    self.assertEqual(runtime.return_value.engine.call_count, int(expected))

    def test_voice_only_binds_identity_and_never_routes_to_c1_or_passive_accept(self):
        self.assertEqual(parse_research_auth_mode('voice_only'), ('voice_only', False, False))
        for pad, distance, decision in (
            ('REAL', 6, E2EDecision.CHALLENGE2_REQUIRED),
            ('REAL', 8, E2EDecision.CHALLENGE2_REQUIRED),
            ('UNCERTAIN', 6, E2EDecision.CHALLENGE2_REQUIRED),
            ('UNCERTAIN', 8, E2EDecision.CHALLENGE2_REQUIRED),
            # S3 always runs its challenge after a face hard deny (evidence only; stays DENY).
            ('SPOOF', 6, E2EDecision.CHALLENGE2_REQUIRED),
            ('REAL', 9, E2EDecision.CHALLENGE2_REQUIRED),
            ('INVALID', None, E2EDecision.PENDING),
        ):
            with self.subTest(pad=pad, distance=distance):
                distances = [] if distance is None else [(distance, 'seif')] * 5
                attempt = AttemptState(auth_mode='voice_only', distances_in_window=distances)
                _init_attempt_session(attempt)
                _plan_c1_instructions_for_attempt(attempt)
                with (
                    patch('live_research_e2e_auth.assess_facenet_continuity', return_value=SimpleNamespace(ok=True)),
                    redirect_stdout(io.StringIO()),
                ):
                    _apply_pad_route(attempt, FrozenPadWindowBuffer(), pad, .98, len(distances), 5)
                self.assertEqual(attempt.last_decision, decision)
                self.assertEqual(attempt.c1_trigger_reasons, [])
                if decision == E2EDecision.CHALLENGE2_REQUIRED:
                    self.assertEqual(attempt.phase, E2EPhase.AWAITING_CHALLENGE2)
                    self.assertEqual(attempt.expected_identity, 'seif')
                    hard = pad == 'SPOOF' or distance == 9
                    self.assertEqual(bool(attempt.pre_c1_hard_deny_reason), hard)
                    if not hard:
                        self.assertIn(REASON_VOICE_ONLY_REQUIRED, attempt.c2_trigger_reasons)

    def test_voice_only_hard_deny_runs_c2_but_never_accepts(self):
        from live_research_e2e_auth import _finish_c2_attempt
        attempt = AttemptState(auth_mode='voice_only', distances_in_window=[(6, 'seif')] * 5)
        _init_attempt_session(attempt)
        with (
            patch('live_research_e2e_auth.assess_facenet_continuity', return_value=SimpleNamespace(ok=True)),
            redirect_stdout(io.StringIO()),
        ):
            _apply_pad_route(attempt, FrozenPadWindowBuffer(), 'SPOOF', .10, 5, 5)
        self.assertEqual(attempt.last_decision, E2EDecision.CHALLENGE2_REQUIRED)
        self.assertEqual(attempt.pre_c1_hard_deny_reason, 'pad_spoof')
        passed = MagicMock(passed=True, fail_reason=None, wer=0., speaker_score=.9, lipsync_score=.9, error=None)
        passed.log_fields.return_value = {}
        with redirect_stdout(io.StringIO()):
            _finish_c2_attempt(attempt, passed)
        self.assertEqual(attempt.last_decision, E2EDecision.DENY)
        self.assertEqual(attempt.last_reason, 'pre_c2_hard_deny:pad_spoof')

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
                        if reject and mode == 'random':
                            expected = 'CHALLENGE1_REQUIRED'
                        elif reject:
                            expected = 'DENY'
                        elif confident and mode == 'passive':
                            expected = 'ACCEPT'
                        elif mode == 'passive':
                            expected = 'DENY'
                        else:
                            expected = 'CHALLENGE1_REQUIRED'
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

    def test_random_pre_c1_hard_deny_forces_c1(self):
        cases = (
            ('SPOOF', [(6.0, 'seif')], 'pad_spoof'),
            ('REAL', [(9.5, 'x')], 'unknown_identity'),
            ('REAL', [], 'identity_unavailable'),
        )
        for pad, distances, base_reason in cases:
            with self.subTest(pad=pad, base_reason=base_reason):
                identity = summarize_identity(distances)
                route = route_after_pad_window(pad_state=pad, identity=identity)
                self.assertEqual(route.decision, E2EDecision.DENY)
                self.assertEqual(route.reason, base_reason)
                route = apply_random_cascade_route(
                    route, mode='random', identity=identity,
                    expected_identity=None, post_challenge1=False,
                )
                self.assertEqual(route.decision, E2EDecision.CHALLENGE1_REQUIRED)
                self.assertEqual(route.reason, REASON_PRE_C1_HARD_DENY_C1)

    def test_random_pre_c1_hard_deny_post_c1_never_accepts(self):
        identity = summarize_identity([(6.0, 'seif')] * 5)
        route = route_after_pad_window(
            pad_state='REAL', identity=identity, post_challenge1=True,
        )
        route = apply_random_cascade_route(
            route, mode='random', identity=identity,
            expected_identity='seif', post_challenge1=True,
        )
        self.assertEqual(route.decision, E2EDecision.ACCEPT)
        route = apply_pre_c1_hard_deny_post_c1(
            route, mode='random', pre_c1_hard_deny_reason='pad_spoof',
        )
        self.assertEqual(route.decision, E2EDecision.DENY)
        self.assertEqual(route.reason, 'pre_c1_pad_spoof')

    def test_random_runner_hard_deny_flow(self):
        cases = (
            ('SPOOF', 0.1, [(6.0, 'seif')] * 5, 'pad_spoof'),
            ('REAL', 0.99, [(9.5, 'x')] * 5, 'unknown_identity'),
            ('REAL', 0.99, [], 'identity_unavailable'),
        )
        for pad, median, distances, hard in cases:
            with self.subTest(hard=hard):
                with patch(
                    'live_research_e2e_auth.assess_facenet_continuity',
                    return_value=SimpleNamespace(ok=True),
                ), redirect_stdout(io.StringIO()):
                    attempt = AttemptState(
                        auth_mode='random',
                        distances_in_window=list(distances),
                    )
                    _init_attempt_session(attempt)
                    n = len(distances) if distances else 0
                    _apply_pad_route(
                        attempt, FrozenPadWindowBuffer(), pad, median, n, max(n, 5),
                    )
                    self.assertEqual(attempt.last_decision, E2EDecision.CHALLENGE1_REQUIRED)
                    self.assertEqual(attempt.pre_c1_hard_deny_reason, hard)
                    self.assertIn('pre_c1_hard_deny', attempt.c1_trigger_reasons)
                    attempt.post_challenge1 = True
                    attempt.distances_in_window = [(6.0, 'seif')] * 5
                    _apply_pad_route(attempt, FrozenPadWindowBuffer(), 'REAL', 0.99, 5, 5)
                    self.assertEqual(attempt.last_decision, E2EDecision.DENY)
                    self.assertEqual(attempt.last_reason, f'pre_c1_{hard}')

    def test_passive_and_random_voice_hard_deny_unchanged(self):
        for mode in ('passive', 'random_voice'):
            with self.subTest(mode=mode):
                identity = summarize_identity([(6.0, 'seif')])
                attempt = AttemptState(auth_mode=mode, distances_in_window=[(6.0, 'seif')] * 5)
                _init_attempt_session(attempt)
                with patch(
                    'live_research_e2e_auth.assess_facenet_continuity',
                    return_value=SimpleNamespace(ok=True),
                ), redirect_stdout(io.StringIO()):
                    _apply_pad_route(attempt, FrozenPadWindowBuffer(), 'SPOOF', 0.1, 5, 5)
                self.assertEqual(attempt.last_decision, E2EDecision.DENY)
                self.assertIsNone(attempt.pre_c1_hard_deny_reason)

    def test_random_no_face_still_immediate_deny(self):
        identity = summarize_identity([])
        attempt = AttemptState(auth_mode='random', distances_in_window=[])
        _init_attempt_session(attempt)
        with patch(
            'live_research_e2e_auth.assess_facenet_continuity',
            return_value=SimpleNamespace(ok=True),
        ), redirect_stdout(io.StringIO()):
            for retries in (0, 1, 2):
                attempt.invalid_retries = retries
                _apply_pad_route(attempt, FrozenPadWindowBuffer(), 'INVALID', None, 0, 5)
                if retries + 1 >= 3:
                    self.assertEqual(attempt.last_decision, E2EDecision.DENY)
                    self.assertEqual(attempt.last_reason, 'pad_invalid_retries_exhausted')
                else:
                    self.assertEqual(attempt.last_decision, E2EDecision.PENDING)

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

    def test_three_sample_collected_voice_saves_and_loads(self):
        calls = []
        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            calls.append(sentence.id)
            return C2Result(passed=True, speech_ms=1800, wer=0), vector(sentence.id - 1)
        with patch('builtins.print'):
            voice, reason = collect_voice_enrollment('seif', utterance)
        self.assertFalse(reason)
        self.assertEqual(voice['voice_valid_utterances'], CONFIG.enrollment_min_utterances)
        self.assertIsNotNone(voice_centroid(voice))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gallery.json'
            with patch('live_enrollment.LIVE_ENROLL_TARGET_COUNT', 1):
                save_live_identity_embeddings('seif', [vector().tolist()], path=path, voice_data=voice)
            record = load_enrollments(path)['identities']['seif']
            self.assertEqual(record['voice_valid_utterances'], CONFIG.enrollment_min_utterances)
            self.assertIsNotNone(voice_centroid(record))

    def test_malformed_two_sample_voice_record_cannot_save(self):
        bad = {'voice_centroid': vector().tolist(), 'voice_valid_utterances': 2,
               'voice_embeddings': [vector().tolist()] * 2}
        self.assertIsNone(voice_centroid(bad))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gallery.json'
            with patch('live_enrollment.LIVE_ENROLL_TARGET_COUNT', 1), self.assertRaises(ValueError):
                save_live_identity_embeddings('seif', [vector().tolist()], path=path, voice_data=bad)
            self.assertFalse(path.exists())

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
            attempt.c2_mic = "laptop:1"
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
            self.assertEqual(raw['c2_mic'], "laptop:1")
            self.assertEqual(rows[0]['c2_mic'], "laptop:1")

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

    def test_protocol_enroll_launches_random_voice_enrollment_only(self):
        import subprocess
        with patch.object(subprocess, 'call', return_value=0) as call:
            run_protocol.main(['enroll'])
        cmd = call.call_args.args[0]
        self.assertIn('--mode', cmd)
        self.assertEqual(cmd[cmd.index('--mode') + 1], 'random_voice')
        self.assertIn('--enrollment-only', cmd)

    def test_protocol_enroll_explicit_passive_face_only(self):
        import subprocess
        with patch.object(subprocess, 'call', return_value=0) as call:
            run_protocol.main(['enroll', '--mode', 'passive'])
        cmd = call.call_args.args[0]
        self.assertEqual(cmd[cmd.index('--mode') + 1], 'passive')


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

    def test_wasapi_conversion_used_for_format_check_and_stream(self):
        import sounddevice as sd

        for host in ('Windows WASAPI', 'Windows DirectSound'):
            with (self.subTest(host=host),
                  patch.object(sd, 'query_devices', return_value={'hostapi': 2}),
                  patch.object(sd, 'query_hostapis', return_value={'name': host}),
                  patch.object(sd, 'WasapiSettings') as convert,
                  patch.object(sd, 'check_input_settings') as check,
                  patch.object(sd, 'InputStream') as stream):
                stream.return_value.time = 1.0
                recorder = AudioRecorder(mic=9)
                recorder.start()
                recorder.stop()
                expected = dict(samplerate=16000, channels=1, dtype='int16', device=9)
                if host == 'Windows WASAPI':
                    convert.assert_called_once_with(auto_convert=True)
                    expected['extra_settings'] = convert.return_value
                else:
                    convert.assert_not_called()
                check.assert_called_once_with(**expected)
                stream.assert_called_once_with(blocksize=480, callback=recorder._callback, **expected)

    def test_adc_jitter_keeps_contiguous_sample_and_speech_timestamps(self):
        recorder = AudioRecorder(mic=9)
        recorder.vad = MagicMock()
        recorder.vad.is_speech.side_effect = [False, True, True]
        block = np.zeros((480, 1), dtype=np.int16)
        for adc in (1.0, 1.029, 1.061):
            recorder._callback(block, 480, SimpleNamespace(inputBufferAdcTime=adc), False)
        self.assertEqual(recorder.error, '')
        audio, times = recorder.samples()
        self.assertEqual(len(audio), 1440)
        np.testing.assert_allclose(np.diff(times), 1 / 16000, atol=1e-12)
        self.assertAlmostEqual(recorder.start_t, times[480])
        self.assertAlmostEqual(recorder.end_t, times[-1] + 1 / 16000)

    def test_cumulative_clock_drift_still_fails_closed(self):
        recorder = AudioRecorder(mic=9)
        block = np.zeros((480, 1), dtype=np.int16)
        for adc in (1.0, 1.039, 1.078):
            recorder._callback(block, 480, SimpleNamespace(inputBufferAdcTime=adc), False)
        self.assertIn('audio_clock_drift: mic=9 offset=18.0 ms', recorder.error)
        self.assertEqual(len(recorder.chunks), 2)

    def test_clock_gap_fails_closed_with_observed_interval(self):
        recorder = AudioRecorder(mic=5)
        block = np.zeros((480, 1), dtype=np.int16)
        recorder._callback(block, 480, SimpleNamespace(inputBufferAdcTime=1.0), False)
        recorder._callback(block, 480, SimpleNamespace(inputBufferAdcTime=1.06), False)
        self.assertIn('audio_clock_gap: mic=5 observed=60.0 ms expected=30.0 ms', recorder.error)
        self.assertEqual(len(recorder.chunks), 1)

    def test_zero_adc_timestamp_is_not_usable_even_with_correct_block(self):
        recorder = AudioRecorder(mic=1)
        recorder._callback(np.zeros((480, 1), dtype=np.int16), 480,
                           SimpleNamespace(inputBufferAdcTime=0.0), False)
        self.assertIn('Microphone 1 returned invalid ADC timestamp 0.0', recorder.error)
        self.assertEqual(recorder.chunks, [])

    def run_runtime(self, *, bad_face=False, enrollment=False, enrollment_retry=False,
                    enroll_asr_debug_dir=None, capture_value=None, analyze_result=None,
                    collect_hud=False, enrollment_progress=None, pad_backend='fasnet'):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True, enroll_asr_debug_dir=enroll_asr_debug_dir)
        runtime.pad_backend = pad_backend
        runtime.hypoc_worker = MagicMock() if pad_backend == 'hypoc' else None
        runtime._engine = MagicMock()
        flags = {'tts_done': False, 'capture_called': False, 'sequence': 0}
        hud = [] if collect_hud else None
        hud_progress = [] if collect_hud else None
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        def read():
            flags['sequence'] += 1
            return True, frame, flags['sequence']
        cap.read.side_effect = read
        spoken = []
        def speak(text, blocking):
            self.assertTrue(blocking)
            spoken.append(text)
            flags['tts_done'] = True
        def record(**kwargs):
            self.assertTrue(flags['tts_done'])
            self.assertTrue(kwargs['wait_for_audio_ready'])
            expected = (_EXPECTED_ENROLLMENT_TTS_RETRY
                        if enrollment and enrollment_retry else _EXPECTED_C2_READ_INSTRUCTION)
            self.assertEqual(spoken, [expected])
            self.assertGreaterEqual(kwargs['response_open_t'], kwargs['issued_t'])
            flags['capture_called'] = True
            if collect_hud and not enrollment:
                kwargs['show_frame'](frame, 'Speak now')
            return capture_value if capture_value is not None else capture()
        def observe(image, stamp):
            return FaceObservation(stamp, 1, .98, .02, 'friend' if bad_face else 'seif', 7.5, .1)

        draw_patch = nullcontext()
        if hud is not None:
            import c2_voice_runtime as runtime_module
            real_draw = runtime_module.draw_c2_prompt

            def trace_draw(display, **kwargs):
                hud.append(kwargs.get('message', ''))
                if kwargs.get('enrollment_progress') is not None:
                    hud_progress.append(kwargs['enrollment_progress'])
                return real_draw(display, **kwargs)

            draw_patch = patch('c2_voice_runtime.draw_c2_prompt', side_effect=trace_draw)

        with patch('c2_voice_runtime.speak_laptop_only', side_effect=speak), \
             patch('c2_voice_runtime.purge_laptop_speech'), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
             patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
             patch('c2_voice_runtime.FaceVerifier', return_value=observe) as verifier, \
             patch('c2_voice_runtime.capture_response', side_effect=record), \
             patch('c2_voice_runtime.analyze_response',
                   return_value=analyze_result if analyze_result is not None else (C2Result(passed=True), vector())), \
             patch('c2_voice_runtime.cv2.imshow'), \
             draw_patch:
            result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                                              gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                                              detector=None, fasnet=None, facenet=None,
                                              poll_key=lambda _: -1, stop_check=lambda: False,
                                              enrollment=enrollment,
                                              enrollment_retry=enrollment_retry,
                                              enrollment_progress=enrollment_progress)
            self.assertEqual(verifier.call_args.kwargs['pad_backend'], pad_backend)
            if capture_value is not None:
                self.assertEqual(capture_value.pad_backend, pad_backend)
                self.assertIs(capture_value.hypoc_worker, runtime.hypoc_worker)
        if hud is not None:
            flags['hud'] = hud
            flags['hud_progress'] = hud_progress
        return result, flags, spoken

    def test_enrollment_speaks_only_the_instruction(self):
        result, flags, spoken = self.run_runtime(enrollment=True)
        self.assertTrue(result.passed)
        self.assertTrue(flags['capture_called'])
        self.assertEqual(spoken, [_EXPECTED_C2_READ_INSTRUCTION])

    def test_hypoc_enrollment_runtime_routes_shared_worker_without_fasnet(self):
        with patch('auth_pipeline.FasNetLiveness', side_effect=AssertionError('FasNet constructed')):
            result, flags, _ = self.run_runtime(
                enrollment=True, pad_backend='hypoc', capture_value=capture())
        self.assertTrue(result.passed)
        self.assertTrue(flags['capture_called'])

    def test_enrollment_runtime_passes_progress_to_hud(self):
        _, flags, _ = self.run_runtime(enrollment=True, collect_hud=True, enrollment_progress=(2, 3))
        self.assertIn((2, 3), flags['hud_progress'])

    def test_auth_runtime_omits_enrollment_progress(self):
        _, flags, _ = self.run_runtime(enrollment=False, collect_hud=True)
        self.assertFalse(flags['hud_progress'])

    def test_enrollment_retry_speaks_repeat_instruction_not_initial(self):
        result, flags, spoken = self.run_runtime(enrollment=True, enrollment_retry=True)
        self.assertTrue(result.passed)
        self.assertEqual(spoken, [_EXPECTED_ENROLLMENT_TTS_RETRY])

    def test_mic_window_only_after_full_sentence_tts_finishes(self):
        result, flags, _ = self.run_runtime()
        self.assertTrue(result.passed)
        self.assertTrue(flags['capture_called'])

    def test_auth_runtime_speaks_read_instruction_and_waits_for_mic_ready(self):
        result, flags, spoken = self.run_runtime(enrollment=False, collect_hud=True)
        self.assertTrue(result.passed)
        self.assertTrue(flags['capture_called'])
        hud = flags['hud']
        expected_phases = (
            'Wait for Speak now.',
            'Preparing microphone...',
            'Speak now',
            'Checking voice...',
        )
        start = 0
        for phase in expected_phases:
            try:
                idx = hud.index(phase, start)
            except ValueError:
                self.fail(f'missing HUD phase {phase!r} in {hud!r}')
            start = idx + 1
        self.assertEqual(spoken, [_EXPECTED_C2_READ_INSTRUCTION])

    def test_identity_change_vetoes_c2_during_tts_or_analysis(self):
        result, _, _ = self.run_runtime(bad_face=True)
        self.assertFalse(result.passed)
        self.assertEqual(result.fail_reason, 'identity_mismatch')

    def test_enrollment_face_veto_during_voice_analysis(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=False, enroll_asr_debug_dir=None)
        runtime._engine = MagicMock()
        calls = {'n': 0}
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read

        def observe(image, stamp):
            calls['n'] += 1
            who = 'seif' if calls['n'] <= 8 else 'intruder'
            return FaceObservation(stamp, 1, .98, .02, who, 7.5, .1)

        capture_val = capture()
        analysis_started = threading.Event()

        def slow_analyze(*_args, **_kwargs):
            analysis_started.set()
            time.sleep(0.25)
            return C2Result(passed=True, speech_ms=1800, wer=0), vector()

        with patch('c2_voice_runtime.FaceVerifier', return_value=observe), \
             patch('c2_voice_runtime.capture_response', return_value=capture_val), \
             patch('c2_voice_runtime.analyze_response', side_effect=slow_analyze), \
             patch('c2_voice_runtime.cv2.imshow'), \
             patch('c2_voice_runtime.unpack_camera_read', side_effect=lambda r: read()):
            result, _ = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertTrue(analysis_started.is_set())
        self.assertFalse(result.passed)
        self.assertEqual(result.fail_reason, 'identity_mismatch')

    def test_enrollment_cancel_before_analysis_does_not_pass(self):
        stopped = {'v': False}

        def stop_check():
            return stopped['v']

        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        runtime._engine = MagicMock()
        seq = {'i': 0}
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read

        def capture_then_cancel(**_kwargs):
            stopped['v'] = True
            return capture()

        analyze_mock = MagicMock(return_value=(C2Result(passed=True), vector()))
        with patch('c2_voice_runtime.FaceVerifier',
                   return_value=lambda i, s: FaceObservation(s, 1, .98, .02, 'seif', 7.5, .1)), \
             patch('c2_voice_runtime.capture_response', side_effect=capture_then_cancel), \
             patch('c2_voice_runtime.analyze_response', analyze_mock), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=stop_check,
                enrollment=True,
            )
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'cancelled')
        analyze_mock.assert_not_called()

    def test_enroll_asr_debug_off_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, flags, _ = self.run_runtime(enrollment=True, enroll_asr_debug_dir=None)
            self.assertTrue(result.passed)
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_enroll_asr_debug_auth_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_runtime(enrollment=False, enroll_asr_debug_dir=Path(tmp))
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_enroll_asr_debug_writes_report_after_enrollment_attempt(self):
        def fake_analyze(capture, *, asr_debug_collector=None, **kwargs):
            if asr_debug_collector is not None:
                asr_debug_collector.update(asr_ran=True, asr_returned=True, asr_text='heard',
                                           wer=.4, asr_input=capture.audio[:3200].copy(),
                                           asr_slice_start_sample=0, asr_slice_end_sample=3200)
            return C2Result(fail_reason='wrong_words', wer=.4, asr_text='heard'), None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = capture()
            cap = replace(base, audio=pcm16_grid_float(base.audio))
            runtime = C2VoiceRuntime(assets=Path('.'), speak=True, enroll_asr_debug_dir=root)
            runtime._engine = MagicMock()
            flags = {'tts_done': False, 'sequence': 0}
            cap_mock = MagicMock()
            frame = np.zeros((480, 640, 3), np.uint8)

            def read():
                flags['sequence'] += 1
                return True, frame, flags['sequence']
            cap_mock.read.side_effect = read

            def speak(text, blocking):
                flags['tts_done'] = True

            def record(**kwargs):
                flags['tts_done'] = True
                return cap

            with patch('c2_voice_runtime.speak_laptop_only', side_effect=speak), \
                 patch('c2_voice_runtime.purge_laptop_speech'), \
                 patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
                 patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
                 patch('c2_voice_runtime.FaceVerifier', return_value=lambda i, s: FaceObservation(s, 1, .98, .02, 'seif', 7.5, .1)), \
                 patch('c2_voice_runtime.capture_response', side_effect=record), \
                 patch('c2_voice_runtime.analyze_response', side_effect=fake_analyze), \
                 patch('c2_voice_runtime.cv2.imshow'):
                result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                                                  gallery=gallery(), enrollment_index={}, cap=cap_mock, window='test',
                                                  detector=None, fasnet=None, facenet=None,
                                                  poll_key=lambda _: -1, stop_check=lambda: False,
                                                  enrollment=True, enrollment_retry=False)
            self.assertEqual(result.fail_reason, 'wrong_words')
            attempts = list(root.iterdir())
            self.assertEqual(len(attempts), 1)
            attempt_dir = attempts[0]
            report = json.loads((attempt_dir / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['expected_sentence'], 'Test sentence.')
            self.assertFalse(report['retry'])
            self.assertEqual(report['actual_transcript'], 'heard')
            self.assertAlmostEqual(report['wer'], .4)
            with wave.open(str(attempt_dir / 'asr_input.wav'), 'rb') as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            np.testing.assert_array_equal(pcm.astype(np.float32) / 32768.0, cap.audio[:3200])

    def test_enroll_asr_debug_capture_failure_without_asr(self):
        from c2_voice import VoiceCapture
        failed = VoiceCapture(audio=np.zeros(8000, np.float32), audio_t=np.arange(8000) / 16000 + 100.0,
                              faces=[], issued_t=99, issued_utc='t', fail_reason='face_lost', speech_ms=900)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, _, _ = self.run_runtime(enrollment=True, enroll_asr_debug_dir=root, capture_value=failed)
            self.assertEqual(result.fail_reason, 'face_lost')
            report = json.loads(next(root.iterdir()).joinpath('report.json').read_text(encoding='utf-8'))
            self.assertIsNone(report['actual_transcript'])
            self.assertIsNone(report['asr_input_wav'])
            self.assertTrue((next(root.iterdir()) / 'full_capture.wav').is_file())

    def test_enroll_asr_debug_export_error_does_not_change_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('c2_voice_runtime.export_enrollment_asr_debug', side_effect=OSError('disk full')):
                result, _, _ = self.run_runtime(
                    enrollment=True, enroll_asr_debug_dir=Path(tmp),
                    analyze_result=(C2Result(passed=True, wer=0), vector()))
            self.assertTrue(result.passed)
            self.assertEqual(result.fail_reason, '')

    def test_auth_warmup_cancel_shows_preview_without_sentence_and_skips_tts_mic(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True)
        load_started = threading.Event()
        release_load = threading.Event()
        hud = {'sentences': [], 'messages': [], 'imshow': 0}

        def slow_engine():
            load_started.set()
            release_load.wait(timeout=2.0)
            return MagicMock()

        runtime.engine = slow_engine  # type: ignore[method-assign]
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read
        poll_hits = {'n': 0}

        def poll(_ms):
            poll_hits['n'] += 1
            if load_started.is_set() and poll_hits['n'] > 4:
                release_load.set()
                return ord('q')
            return -1

        import c2_voice_runtime as runtime_module
        real_draw = runtime_module.draw_c2_prompt

        def trace_draw(display, **kwargs):
            hud['sentences'].append(kwargs.get('sentence', ''))
            hud['messages'].append(kwargs.get('message', ''))
            return real_draw(display, **kwargs)

        speak_mock = MagicMock()
        capture_mock = MagicMock()

        with patch('c2_voice_runtime.draw_c2_prompt', side_effect=trace_draw), \
             patch('c2_voice_runtime.cv2.imshow', side_effect=lambda *_: hud.update(imshow=hud['imshow'] + 1)), \
             patch('c2_voice_runtime.speak_laptop_only', speak_mock), \
             patch('c2_voice_runtime.capture_response', capture_mock), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Secret challenge sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=poll, stop_check=lambda: False,
                enrollment=False,
            )
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'cancelled')
        speak_mock.assert_not_called()
        capture_mock.assert_not_called()
        self.assertGreaterEqual(hud['imshow'], 3)
        self.assertIn('Preparing voice check...', hud['messages'])
        self.assertTrue(all(s == '' for s in hud['sentences']))

    def test_auth_identity_mismatch_before_speaking_skips_capture_and_analysis(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True)
        runtime._engine = MagicMock()
        tts_started = threading.Event()
        tts_finished = threading.Event()
        calls = {'n': 0}
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read

        def observe(image, stamp):
            calls['n'] += 1
            if tts_started.is_set():
                return FaceObservation(stamp, 1, .98, .02, 'intruder', 8.25, .1)
            return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)

        def slow_speak(text, blocking):
            tts_started.set()
            tts_finished.wait(timeout=2.0)

        capture_mock = MagicMock()
        analyze_mock = MagicMock()

        with patch('c2_voice_runtime.FaceVerifier', return_value=observe), \
             patch('c2_voice_runtime.speak_laptop_only', side_effect=slow_speak), \
             patch('c2_voice_runtime.purge_laptop_speech'), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
             patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
             patch('c2_voice_runtime.capture_response', capture_mock), \
             patch('c2_voice_runtime.analyze_response', analyze_mock), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=lambda: False,
                enrollment=False,
            )
            tts_finished.set()
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'identity_mismatch')
        capture_mock.assert_not_called()
        analyze_mock.assert_not_called()
        self.assertTrue(tts_started.is_set())
        self.assertGreaterEqual(calls['n'], 1)
        self.assertIn('stage=instructions', result.error)
        self.assertIn('expected=seif', result.error)
        self.assertIn('observed=intruder', result.error)
        self.assertIn('observed_l2=8.25', result.error)

    def test_enrollment_warmup_cancel_waits_for_worker_and_clears_engine(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        load_started = threading.Event()
        release_load = threading.Event()

        def slow_engine():
            load_started.set()
            release_load.wait(timeout=2.0)
            raise RuntimeError('warmup failed')

        runtime.engine = slow_engine  # type: ignore[method-assign]
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read
        poll_hits = {'n': 0}

        def poll(_ms):
            poll_hits['n'] += 1
            if load_started.is_set() and poll_hits['n'] > 3:
                return ord('q')
            return -1

        with patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=poll, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertIsNone(emb)
        self.assertIn(result.fail_reason, ('cancelled', 'models_unavailable'))
        self.assertIsNone(runtime._engine)

    def test_enrollment_analysis_veto_drains_worker_before_return(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        runtime._engine = MagicMock()
        analysis_started = threading.Event()
        analysis_done = threading.Event()
        veto_observed = threading.Event()
        release = threading.Event()
        polls_after_veto = {'n': 0}

        def slow_analyze(*_args, **_kwargs):
            analysis_started.set()
            release.wait(timeout=2.0)
            analysis_done.set()
            return C2Result(passed=True, speech_ms=1800, wer=0), vector()

        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read

        def observe(image, stamp):
            if not analysis_started.is_set():
                return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)
            if not analysis_started.wait(timeout=2.0):
                self.fail('analysis never started')
            if not veto_observed.is_set():
                veto_observed.set()
                return FaceObservation(stamp, 1, .98, .02, 'intruder', 7.5, .1)
            return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)

        def poll_key(_ms):
            if veto_observed.is_set():
                polls_after_veto['n'] += 1
                if polls_after_veto['n'] == 2:
                    release.set()
            return -1

        with patch('c2_voice_runtime.FaceVerifier', return_value=observe), \
             patch('c2_voice_runtime.capture_response', return_value=capture()), \
             patch('c2_voice_runtime.analyze_response', side_effect=slow_analyze), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=poll_key, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertTrue(release.is_set())
        self.assertTrue(analysis_started.is_set())
        self.assertTrue(analysis_done.is_set())
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'identity_mismatch')

    def test_enrollment_latched_cancel_overrides_capture_face_lost(self):
        from c2_voice import VoiceCapture
        failed = VoiceCapture(audio=np.zeros(8000, np.float32), audio_t=np.arange(8000) / 16000 + 100.0,
                              faces=[], issued_t=99, issued_utc='t', fail_reason='face_lost',
                              error='observation', speech_ms=900)
        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        runtime._engine = MagicMock()
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read
        in_capture = {'v': False}

        def capture_during_cancel(**_kwargs):
            in_capture['v'] = True
            self.assertTrue(_kwargs['show_frame'](frame, 'Speak now'))
            return failed

        def poll_key(_ms):
            return ord('Q') if in_capture['v'] else -1

        with patch('c2_voice_runtime.FaceVerifier',
                   return_value=lambda i, s: FaceObservation(s, 1, .98, .02, 'seif', 7.5, .1)), \
             patch('c2_voice_runtime.capture_response', side_effect=capture_during_cancel), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=poll_key, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'cancelled')
        self.assertEqual(result.error, '')

    def test_enrollment_cancel_on_checking_voice_skips_analysis(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        runtime._engine = MagicMock()
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}
        checking_voice = {'seen': False}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read
        analyze_mock = MagicMock(return_value=(C2Result(passed=True), vector()))

        import c2_voice_runtime as runtime_module
        real_draw = runtime_module.draw_c2_prompt

        def trace_draw(display, **kwargs):
            if kwargs.get('message') == 'Checking voice...':
                checking_voice['seen'] = True
            return real_draw(display, **kwargs)

        def poll(_ms):
            if checking_voice['seen']:
                return ord('Q')
            return -1

        with patch('c2_voice_runtime.FaceVerifier',
                   return_value=lambda i, s: FaceObservation(s, 1, .98, .02, 'seif', 7.5, .1)), \
             patch('c2_voice_runtime.capture_response', return_value=capture()), \
             patch('c2_voice_runtime.analyze_response', analyze_mock), \
             patch('c2_voice_runtime.draw_c2_prompt', side_effect=trace_draw), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=poll, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'cancelled')
        analyze_mock.assert_not_called()

    def test_no_voice_enrollment_does_not_start_models_tts_or_mic(self):
        runtime = C2VoiceRuntime(assets=Path('.'))
        with patch.object(runtime, 'engine') as engine:
            result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                                              gallery={'identities': {'seif': {'embeddings': [[1]]}}},
                                              enrollment_index={}, cap=None, window='test', detector=None,
                                              fasnet=None, facenet=None, poll_key=None, stop_check=lambda: False)
        self.assertEqual(result.fail_reason, 'no_voice_enrollment')
        engine.assert_not_called()

    def test_startup_warmup_caches_only_after_a_successful_warmup(self):
        partial, ready = MagicMock(), MagicMock()
        partial.transcribe.side_effect = RuntimeError('warm-up failed')
        factory = MagicMock(side_effect=[partial, ready])
        runtime = C2VoiceRuntime(assets=Path('.'), engine_factory=factory)

        with self.assertRaisesRegex(RuntimeError, 'warm-up failed'):
            runtime.engine()
        self.assertIs(runtime.engine(), ready)
        self.assertIs(runtime.engine(), ready)
        self.assertEqual(factory.call_count, 2)
        ready.mouth_from_bbox.assert_called_once()
        ready.transcribe.assert_called_once()

    def test_enrollment_preview_never_regresses_past_newest_read(self):
        import c2_voice_runtime as runtime_module

        runtime = C2VoiceRuntime(assets=Path('.'), speak=False)
        runtime._engine = MagicMock()
        seq = {'i': 0}
        fail_next = {'v': False}
        release_verify = threading.Event()
        hud = {'evidence': 0, 'failed_read': None, 'speak_now': None, 'last_display': 0}
        newer_seen = {'n': 0}

        def marked_frame(marker):
            frame = np.zeros((480, 640, 3), np.uint8)
            frame[0, 0, 0] = marker
            return frame

        cap = MagicMock()

        def read():
            if fail_next['v']:
                fail_next['v'] = False
                return False, None, None
            seq['i'] += 1
            return True, marked_frame(seq['i']), seq['i']

        cap.read.side_effect = read

        def face_verifier(_image, stamp):
            release_verify.wait(timeout=2.0)
            return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)

        real_draw = runtime_module.draw_c2_prompt

        def preserve_marker_draw(display, **kwargs):
            marker = display[0, 0, 0].copy()
            real_draw(display, **kwargs)
            display[0, 0, 0] = marker

        def trace_imshow(_window, display):
            marker = int(display[0, 0, 0])
            hud['last_display'] = marker
            if hud['evidence'] <= 0 or marker <= hud['evidence']:
                return
            newer_seen['n'] += 1
            if newer_seen['n'] == 1:
                fail_next['v'] = True
            elif hud['failed_read'] is None:
                hud['failed_read'] = marker
                release_verify.set()

        def capture_preview_order(**kwargs):
            ok, img, _tok, stamp = kwargs['read_frame']()
            self.assertTrue(ok)
            hud['evidence'] = int(img[0, 0, 0])
            kwargs['observe_frame'](img, stamp)
            self.assertTrue(release_verify.wait(timeout=2.0))
            kwargs['show_frame'](img, 'Speak now')
            hud['speak_now'] = hud['last_display']
            return capture()

        with patch('c2_voice_runtime.FaceVerifier', return_value=face_verifier), \
             patch('c2_voice_runtime.capture_response', side_effect=capture_preview_order), \
             patch('c2_voice_runtime.analyze_response',
                   return_value=(C2Result(passed=True, speech_ms=1800, wer=0), vector())), \
             patch('c2_voice_runtime.draw_c2_prompt', side_effect=preserve_marker_draw), \
             patch('c2_voice_runtime.cv2.imshow', side_effect=trace_imshow):
            result, _ = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=lambda: False,
                enrollment=True,
            )
        self.assertTrue(result.passed)
        self.assertGreater(hud['evidence'], 0)
        self.assertGreater(hud['failed_read'], hud['evidence'])
        self.assertGreaterEqual(hud['speak_now'], hud['failed_read'])

    def test_auth_identity_mismatch_l2_9_147_during_instructions_skips_mic_and_asr(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True)
        runtime._engine = MagicMock()
        tts_started = threading.Event()
        tts_finished = threading.Event()
        calls = {'n': 0}
        cap = MagicMock()
        frame = np.zeros((480, 640, 3), np.uint8)
        seq = {'i': 0}

        def read():
            seq['i'] += 1
            return True, frame, seq['i']

        cap.read.side_effect = read

        def observe(image, stamp):
            calls['n'] += 1
            if calls['n'] >= 2 and tts_started.is_set():
                return FaceObservation(stamp, 1, .98, .02, 'seif', 9.147, .1)
            return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)

        def slow_speak(text, blocking):
            tts_started.set()
            tts_finished.wait(timeout=2.0)

        capture_mock = MagicMock()
        analyze_mock = MagicMock()

        with patch('c2_voice_runtime.FaceVerifier', return_value=observe), \
             patch('c2_voice_runtime.speak_laptop_only', side_effect=slow_speak), \
             patch('c2_voice_runtime.purge_laptop_speech'), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
             patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
             patch('c2_voice_runtime.capture_response', capture_mock), \
             patch('c2_voice_runtime.analyze_response', analyze_mock), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=lambda: False,
                enrollment=False,
            )
            tts_finished.set()
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'identity_mismatch')
        capture_mock.assert_not_called()
        analyze_mock.assert_not_called()
        self.assertGreaterEqual(calls['n'], 2)
        self.assertIn('stage=instructions', result.error)
        self.assertIn('expected=seif', result.error)
        self.assertIn('observed=seif', result.error)
        self.assertIn('observed_l2=9.147', result.error)

    def test_auth_veto_during_blocked_verifier_skips_mic(self):
        runtime = C2VoiceRuntime(assets=Path('.'), speak=True)
        runtime._engine = MagicMock()
        tts_started = threading.Event()
        tts_finished = threading.Event()
        verifier_started = threading.Event()
        release_verify = threading.Event()
        seq = {'i': 0}
        calls = {'n': 0}
        paints = {'n': 0}

        def marked_frame(marker):
            frame = np.zeros((480, 640, 3), np.uint8)
            frame[0, 0, 0] = marker
            return frame

        cap = MagicMock()

        def read():
            seq['i'] += 1
            return True, marked_frame(seq['i']), seq['i']

        cap.read.side_effect = read

        def face_verifier(_image, stamp):
            calls['n'] += 1
            if calls['n'] == 1:
                tts_started.wait(timeout=2.0)
                verifier_started.set()
                release_verify.wait(timeout=2.0)
                return FaceObservation(stamp, 1, .98, .02, 'intruder', 8.0, .1)
            return FaceObservation(stamp, 1, .98, .02, 'seif', 7.5, .1)

        def slow_speak(_text, blocking):
            tts_started.set()
            tts_finished.wait(timeout=2.0)

        def trace_imshow(_window, display):
            if not verifier_started.is_set():
                return
            marker = int(display[0, 0, 0])
            if marker > 0:
                paints['n'] += 1
                if paints['n'] >= 2:
                    release_verify.set()

        capture_mock = MagicMock()
        analyze_mock = MagicMock()

        with patch('c2_voice_runtime.FaceVerifier', return_value=face_verifier), \
             patch('c2_voice_runtime.speak_laptop_only', side_effect=slow_speak), \
             patch('c2_voice_runtime.purge_laptop_speech'), \
             patch('c2_voice_runtime.laptop_tts_engine_name', return_value='sapi_win32com'), \
             patch('c2_voice_runtime.laptop_speech_idle', return_value=True), \
             patch('c2_voice_runtime.capture_response', capture_mock), \
             patch('c2_voice_runtime.analyze_response', analyze_mock), \
             patch('c2_voice_runtime.cv2.imshow', side_effect=trace_imshow):
            result, emb = runtime.run_utterance(
                Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test',
                detector=None, fasnet=None, facenet=None,
                poll_key=lambda _: -1, stop_check=lambda: False,
                enrollment=False,
            )
            tts_finished.set()
        self.assertIsNone(emb)
        self.assertEqual(result.fail_reason, 'identity_mismatch')
        self.assertGreaterEqual(paints['n'], 2)
        capture_mock.assert_not_called()
        analyze_mock.assert_not_called()
        self.assertIn('stage=instructions', result.error)


class C2MicDefaultTests(unittest.TestCase):
    def test_robot_camera_defaults_robot_mic(self) -> None:
        from live_research_e2e_auth import apply_post_parse_defaults, build_arg_parser

        args = build_arg_parser().parse_args(["--camera", "robot", "--robot-ip", "192.168.1.1"])
        apply_post_parse_defaults(args)
        self.assertEqual(args.c2_mic, "robot")

    def test_webcam_default_mic_none(self) -> None:
        from live_research_e2e_auth import apply_post_parse_defaults, build_arg_parser

        args = build_arg_parser().parse_args([])
        apply_post_parse_defaults(args)
        self.assertIsNone(args.c2_mic)

    def test_explicit_laptop_mic_index(self) -> None:
        from live_research_e2e_auth import apply_post_parse_defaults, build_arg_parser

        args = build_arg_parser().parse_args(["--c2-mic", "3"])
        apply_post_parse_defaults(args)
        self.assertEqual(args.c2_mic, 3)

    def test_c2_mic_logged_on_finish(self) -> None:
        attempt = AttemptState(auth_mode="voice_only")
        _init_attempt_session(attempt)
        attempt.c2_mic = "robot"
        with redirect_stdout(io.StringIO()):
            _finish_c2_attempt(attempt, C2Result(passed=True, sentence_id=1))
        self.assertEqual(attempt.c2_fields.get("c2_mic"), "robot")

    def test_file_injection_mic_label(self) -> None:
        from live_research_e2e_auth import c2_mic_log_label

        self.assertEqual(c2_mic_log_label("robot", audio_injection=object()), "file")


if __name__ == '__main__':
    unittest.main()
