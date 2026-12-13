"""Synthetic C2 security gates; all file writes use TemporaryDirectory."""
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import wave
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import threading

import numpy as np

from c2_voice import (ASSETS, CHALLENGE_SENTENCES, ENROLLMENT_SENTENCES, CONFIG,
                      AudioRecorder, C2Result, FaceObservation, Sentence, SentencePicker,
                      VoiceCapture, analyze_response, capture_response,
                      collect_voice_enrollment, export_enrollment_asr_debug, face_failure,
                      forced_sentence_id_from_env, normalize_text, pick_b3_challenge_sentence,
                      resolve_enroll_asr_debug_dir, voice_centroid, wer, write_mono_pcm16_wav)
import os


def vector(index=0):
    x = np.zeros(256, np.float32)
    x[index] = 1
    return x


def gallery():
    return {'identities': {'seif': {'voice_centroid': vector().tolist(), 'voice_valid_utterances': 5},
                           'friend': {'voice_centroid': vector(1).tolist(), 'voice_valid_utterances': 5}}}


class EnrollmentFeedbackTests(unittest.TestCase):
    def test_retry_shows_same_sentence_before_cancellable_next_attempt(self):
        sequence = []

        def run(sentence, *, enrollment, enrollment_retry=False, enrollment_progress=None):
            self.assertTrue(enrollment)
            sequence.append(('attempt', sentence.id, enrollment_retry, enrollment_progress))
            return C2Result(fail_reason='wrong_words', wer=.5, speech_ms=2200), None

        def feedback(sentence, message, enrollment_progress=None):
            sequence.append(('feedback', sentence.id, enrollment_progress))
            self.assertIn('Try again', message)
            return sequence.count(('feedback', 1, (1, 3))) == 2

        with patch('builtins.print') as output:
            data, reason = collect_voice_enrollment('seif', run, show_feedback=feedback)
        self.assertIsNone(data)
        self.assertEqual(reason, 'cancelled')
        self.assertEqual(sequence, [('attempt', 1, False, (1, 3)), ('feedback', 1, (1, 3)),
                                    ('attempt', 1, True, (1, 3)), ('feedback', 1, (1, 3))])
        self.assertIn('reason=wrong_words speech_ms=2200 wer=0.5', output.call_args.args[0])


class FakeEngine:
    text = CHALLENGE_SENTENCES[0]
    speaker = vector()
    def transcribe(self, audio):
        return self.text, 1.0
    def embedding(self, audio):
        return self.speaker, .1, .2


def capture():
    at = 100 + np.arange(16000 * 3) / 16000
    faces = [FaceObservation(100 + i / 30, 1, .98, .02, 'seif', 7.5, .1)
             for i in range(90)]
    return VoiceCapture(audio=np.sin(np.arange(len(at)) * .1).astype(np.float32) * .1,
                        audio_t=at, faces=faces, issued_t=99, issued_utc='issued',
                        response_start_t=100.1, response_end_t=102.1, speech_ms=1800,
                        ended_by_silence=True)


def pcm16_grid_float(audio):
    pcm = np.clip(np.round(audio.astype(np.float64) * 32768.0), -32768, 32767).astype(np.int16)
    return pcm.astype(np.float32) / 32768.0


class C2CoreTests(unittest.TestCase):
    def run_check(self, value=None, engine=None, db=None, enrollment=False):
        with patch('c2_voice.lip_score', return_value={'score': .8, 'lag_ms': 10}):
            return analyze_response(value or capture(), sentence=Sentence(1, CHALLENGE_SENTENCES[0]),
                                    expected_user='seif', gallery=gallery() if db is None else db,
                                    engine=engine or FakeEngine(), enrollment=enrollment)[0]

    def test_exact_pool_lengths_and_disjoint(self):
        self.assertEqual((len(CHALLENGE_SENTENCES), len(ENROLLMENT_SENTENCES)), (30, 6))
        self.assertFalse(set(CHALLENGE_SENTENCES) & set(ENROLLMENT_SENTENCES))
        self.assertEqual(len(set(CHALLENGE_SENTENCES)), 30)
        for text in CHALLENGE_SENTENCES:
            self.assertTrue(7 <= len(text.split()) <= 12, text)
            self.assertTrue(text.isascii())

    def test_force_sentence_env(self):
        env_key = "VIGIL_C2_FORCE_SENTENCE"
        old = os.environ.get(env_key)
        try:
            os.environ[env_key] = "7"
            self.assertEqual(forced_sentence_id_from_env(), 7)
            used: set[int] = set()
            s = pick_b3_challenge_sentence(used=used)
            self.assertEqual((s.id, used), (7, {7}))
            os.environ[env_key] = "999"
            with self.assertRaises(ValueError):
                forced_sentence_id_from_env()
            os.environ[env_key] = "nope"
            with self.assertRaises(ValueError):
                forced_sentence_id_from_env()
        finally:
            if old is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old
        used2: set[int] = set()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_key, None)
            rng = random.Random(0)
            a = pick_b3_challenge_sentence(used=used2, rng=rng)
            b = pick_b3_challenge_sentence(used=used2, rng=rng)
            self.assertNotEqual(a.id, b.id)

    def test_random_pool_no_session_or_consecutive_user_repeats(self):
        picker, used = SentencePicker(), set()
        rng = random.Random(1)
        previous = picker.pick('seif', used, rng=rng)
        next_session = picker.pick('seif', set(), rng=rng)
        self.assertNotEqual(previous.id, next_session.id)
        picks = [previous.id] + [picker.pick('seif', used, rng=rng).id for _ in range(29)]
        self.assertEqual(len(set(picks)), 30)
        # Exhausted pool starts a new cycle, never repeating the last sentence.
        again = picker.pick('seif', used, rng=rng)
        self.assertNotEqual(again.id, picks[-1])
        self.assertEqual(used, {again.id})

    def test_normalization_and_order(self):
        self.assertEqual(normalize_text('The train leaves at 9.'), normalize_text('the train leaves at nine'))
        self.assertEqual(wer('A B C', 'a b c.'), 0)
        self.assertGreater(wer('A B C', 'C B A'), 0)

    def test_all_checks_pass_and_best_other_logged(self):
        result = self.run_check()
        self.assertTrue(result.passed)
        self.assertTrue(result.words_ok and result.speaker_ok and result.lipsync_ok and result.face_ok)
        self.assertAlmostEqual(result.speaker_score, 1)
        self.assertEqual(result.speaker_best_other, 'friend')
        self.assertAlmostEqual(result.speaker_best_other_score, 0)
        self.assertEqual(result.threshold_status, 'OPERATING_POINT_NOT_CALIBRATED')

    def test_post_c1_uncertain_face_allowed_but_same_user_required(self):
        result = self.run_check()
        self.assertTrue(result.passed)  # PAD=.98 and L2=7.5 remain uncertain.
        value = capture()
        value.faces[20] = replace(value.faces[20], identity='friend')
        self.assertEqual(self.run_check(value).fail_reason, 'identity_mismatch')

    def test_missing_or_invalid_voice_enrollment(self):
        for record in ({}, {'voice_centroid': vector().tolist()},
                       {'voice_centroid': [0] * 256, 'voice_valid_utterances': 5},
                       {'voice_centroid': [1, 0], 'voice_valid_utterances': 5},
                       {'voice_centroid': vector().tolist(), 'voice_valid_utterances': 2}):
            with self.subTest(record=record):
                self.assertIsNone(voice_centroid(record))
                self.assertEqual(self.run_check(db={'identities': {'seif': record}}).fail_reason, 'no_voice_enrollment')

    def test_voice_centroid_accepts_three_and_legacy_five_or_six(self):
        for count in (3, 5, 6):
            with self.subTest(count=count):
                record = {'voice_centroid': vector().tolist(), 'voice_valid_utterances': count}
                self.assertIsNotNone(voice_centroid(record))
        self.assertIsNone(voice_centroid({'voice_centroid': vector().tolist(), 'voice_valid_utterances': 2}))

    def test_wrong_words_including_single_word_and_order(self):
        for text in ('wrong words', ' '.join(reversed(CHALLENGE_SENTENCES[0].split())),
                     'entirely different sentence with many errors'):
            engine = FakeEngine()
            engine.text = text
            result = self.run_check(engine=engine)
            self.assertEqual(result.fail_reason, 'wrong_words')
            self.assertFalse(result.words_ok)

    def test_wrong_speaker_even_when_words_and_lips_pass(self):
        engine = FakeEngine()
        engine.speaker = vector(1)
        result = self.run_check(engine=engine)
        self.assertEqual(result.fail_reason, 'wrong_speaker')
        self.assertEqual(result.speaker_best_other, 'friend')

    def test_no_lip_sync_and_invalid_lip_signal(self):
        for score in (None, .34, -.5):
            with self.subTest(score=score), patch('c2_voice.lip_score', return_value={'score': score, 'lag_ms': None}):
                result, _ = analyze_response(capture(), sentence=Sentence(1, CHALLENGE_SENTENCES[0]),
                                             expected_user='seif', gallery=gallery(), engine=FakeEngine())
                self.assertEqual(result.fail_reason, 'no_lip_sync')

    def test_capture_failure_reasons_are_preserved(self):
        for reason in ('timeout', 'multiple_faces', 'face_lost', 'pad_spoof', 'identity_mismatch',
                       'response_before_challenge', 'capture_error', 'audio_error', 'cancelled'):
            with self.subTest(reason=reason):
                value = capture()
                value.fail_reason = reason
                self.assertEqual(self.run_check(value).fail_reason, reason)

    def test_speech_duration_silence_timeout_and_early_response(self):
        for updates, reason in [({'speech_ms': 0}, 'no_speech'), ({'speech_ms': 1499}, 'no_speech'),
                                ({'ended_by_silence': False}, 'timeout'),
                                ({'response_start_t': 98}, 'response_before_challenge')]:
            with self.subTest(reason=reason):
                value = replace(capture(), **updates)
                self.assertEqual(self.run_check(value).fail_reason, reason)

    def test_face_failures_each_frame(self):
        changes = [({'face_count': 0}, 'face_lost'), ({'face_count': 2}, 'multiple_faces'),
                   ({'pad_spoof': .85}, 'pad_spoof'), ({'l2': 9}, 'identity_mismatch'),
                   ({'l2': float('nan')}, 'face_evidence_unavailable'),
                   ({'pad_real': None}, 'face_evidence_unavailable'),
                   ({'error': 'inference failed'}, 'face_evidence_unavailable')]
        for updates, reason in changes:
            with self.subTest(reason=reason):
                value = capture()
                value.faces[15] = replace(value.faces[15], **updates)
                self.assertEqual(self.run_check(value).fail_reason, reason)

    def test_face_failure_numpy_error_does_not_raise(self):
        obs = replace(capture().faces[0], error=np.array(['bad', 'evidence']))
        self.assertEqual(face_failure(obs, 'seif'), 'face_evidence_unavailable')

    def test_face_failure_numpy_l2_vector_does_not_raise(self):
        obs = replace(capture().faces[0], l2=np.array([5.0, 9.0]))
        self.assertEqual(face_failure(obs, 'seif'), 'face_evidence_unavailable')

    def test_face_failure_numpy_identity_scalar_ok(self):
        obs = replace(capture().faces[0], identity=np.array('seif'))
        self.assertEqual(face_failure(obs, 'seif'), '')

    def test_format_capture_error_includes_traceback_line(self):
        from c2_voice import _format_capture_error
        try:
            raise ValueError('boom')
        except ValueError as exc:
            text = _format_capture_error(exc)
        self.assertIn('ValueError: boom', text)
        self.assertIn('|', text)
        self.assertTrue(text.rsplit('|', 1)[-1].strip().endswith('ValueError: boom'))

    def test_capture_response_survives_numpy_observation_error(self):
        seq = iter(range(1, 20))

        def read_frame():
            return True, np.zeros((48, 64, 3), np.uint8), next(seq), 100.0

        bad = replace(capture().faces[0], error=np.array(['x', 'y']))

        def observe(_image, _t):
            return bad

        recorder = SimpleNamespace(
            chunks=[], done=threading.Event(),
            samples=lambda: (np.empty(0, np.float32), np.empty(0, np.float64)),
            speech_ms=0, ended_by_silence=False, start_t=None, end_t=None, error='',
            start=lambda: None, stop=lambda: None,
        )
        cap = capture_response(
            read_frame=read_frame,
            observe_frame=observe,
            show_frame=lambda _i, _m: False,
            expected_user='seif',
            issued_t=99.0,
            issued_utc='issued',
            response_open_t=100.0,
            recorder_factory=lambda **_: recorder,
            clock=lambda: 100.0,
        )
        self.assertEqual(cap.fail_reason, 'face_evidence_unavailable')
        self.assertNotEqual(cap.fail_reason, 'capture_error')

    def test_missing_face_coverage_and_nonmonotonic_audio(self):
        value = capture()
        value.faces = value.faces[:15]
        self.assertEqual(self.run_check(value).fail_reason, 'face_lost')
        value = capture()
        value.audio_t[10] = value.audio_t[9]
        self.assertEqual(self.run_check(value).fail_reason, 'audio_error')

    def test_backend_failure_never_accepts(self):
        engine = FakeEngine()
        engine.transcribe = lambda _: (_ for _ in ()).throw(RuntimeError('test backend error'))
        result = self.run_check(engine=engine)
        self.assertEqual(result.fail_reason, 'analysis_error')
        self.assertIn('test backend error', result.error)

    def test_enrollment_uses_relaxed_wer_without_existing_voice_or_lip_gate(self):
        engine = FakeEngine()
        engine.text = CHALLENGE_SENTENCES[0].replace('morning', 'evening')
        result = self.run_check(engine=engine, db={}, enrollment=True)
        self.assertTrue(result.passed)
        self.assertGreater(result.wer, 0)

    def test_enrollment_three_first_pass_success_stops_at_three(self):
        calls = []
        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            calls.append((sentence.id, enrollment_retry, enrollment_progress))
            return C2Result(passed=True, speech_ms=1800, wer=0), vector(sentence.id - 1)
        data, reason = collect_voice_enrollment('seif', utterance)
        self.assertFalse(reason)
        self.assertEqual(data['voice_valid_utterances'], CONFIG.enrollment_min_utterances)
        self.assertEqual(len(calls), CONFIG.enrollment_min_utterances)
        self.assertEqual([c[0] for c in calls], [1, 2, 3])
        self.assertEqual([c[2] for c in calls], [(1, 3), (2, 3), (3, 3)])
        self.assertIsNotNone(voice_centroid(data))

    def test_enrollment_succeeds_on_fifth_attempt_after_two_failures(self):
        calls = []
        log_lines = []

        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            calls.append((sentence.id, enrollment_retry, enrollment_progress))
            if len(calls) <= 2:
                return C2Result(fail_reason='wrong_words', wer=1, speech_ms=1800), None
            return C2Result(passed=True, speech_ms=1800, wer=0), vector(len(calls) - 3)

        def capture_print(*args, **kwargs):
            if args:
                log_lines.append(str(args[0]))

        with patch('builtins.print', side_effect=capture_print):
            data, reason = collect_voice_enrollment('seif', utterance)
        self.assertFalse(reason)
        self.assertEqual(len(calls), 5)
        self.assertEqual(
            calls,
            [(1, False, (1, 3)), (1, True, (1, 3)), (1, True, (1, 3)), (2, False, (2, 3)), (3, False, (3, 3))],
        )
        self.assertEqual(data['voice_valid_utterances'], 3)
        self.assertIn('reason=ok speech_ms=1800', log_lines[-1])
        self.assertIn('accepted=3/3', log_lines[-1])

    def test_enrollment_total_attempt_cap_five_across_retries_and_skips(self):
        calls = []
        feedback_messages = []

        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            calls.append(sentence.id)
            return C2Result(fail_reason='wrong_words', wer=1, speech_ms=1800), None

        def feedback(sentence, message, enrollment_progress=None):
            feedback_messages.append(message)
            return False

        with patch('builtins.print'):
            data, reason = collect_voice_enrollment('seif', utterance, show_feedback=feedback)
        self.assertIsNone(data)
        self.assertEqual(reason, 'insufficient_voice_enrollment')
        self.assertEqual(len(calls), CONFIG.enrollment_max_attempts)
        self.assertEqual(calls, [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
        self.assertEqual(len(feedback_messages), CONFIG.enrollment_max_attempts)
        self.assertIn('skipped', feedback_messages[2].lower())
        self.assertIn('Try again', feedback_messages[3])
        self.assertEqual(feedback_messages[-1], 'Voice enrollment failed: 0/3 needed.')

    def test_enrollment_fewer_than_three_after_five_attempts_no_partial(self):
        calls = []
        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            calls.append(sentence.id)
            if len(calls) == 5:
                return C2Result(passed=True, speech_ms=1800, wer=0), vector()
            return C2Result(fail_reason='wrong_words', wer=1, speech_ms=1800), None
        with patch('builtins.print'):
            data, reason = collect_voice_enrollment('seif', utterance)
        self.assertIsNone(data)
        self.assertEqual(reason, 'insufficient_voice_enrollment')
        self.assertEqual(len(calls), CONFIG.enrollment_max_attempts)

    def test_enrollment_failure_and_cancel_do_not_return_partial_data(self):
        for reason in ('wrong_words', 'cancelled'):
            calls = []
            def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
                calls.append(sentence.id)
                return C2Result(fail_reason=reason), None
            data, result_reason = collect_voice_enrollment('seif', utterance)
            self.assertIsNone(data)
            if reason == 'cancelled':
                self.assertEqual(len(calls), 1)
            else:
                self.assertEqual(result_reason, 'insufficient_voice_enrollment')
                self.assertEqual(len(calls), CONFIG.enrollment_max_attempts)

    def test_log_schema_includes_all_checks_and_no_raw_audio(self):
        fields = self.run_check().log_fields()
        for key in ('c2_sentence', 'c2_sentence_id', 'c2_asr_text', 'c2_wer', 'c2_speaker_score',
                    'c2_speaker_best_other', 'c2_speaker_best_other_score', 'c2_lipsync_score',
                    'c2_lipsync_lag_ms', 'c2_speech_ms', 'c2_timings_ms', 'c2_fail_reason',
                    'c2_decision', 'c2_pad_median', 'c2_l2_median'):
            self.assertIn(key, fields)
        self.assertNotIn('audio', fields)
        self.assertNotIn('embedding', fields)

    def test_enrollment_retry_flag_first_attempt_then_retry(self):
        retries = []

        def utterance(sentence, enrollment, enrollment_retry=False, enrollment_progress=None):
            retries.append(enrollment_retry)
            if sentence.id == 1 and not enrollment_retry:
                return C2Result(fail_reason='wrong_words', wer=.5, speech_ms=2000), None
            return C2Result(passed=True, speech_ms=2000, wer=0), vector(sentence.id - 1)

        with patch('builtins.print'):
            data, reason = collect_voice_enrollment('seif', utterance)
        self.assertFalse(reason)
        self.assertEqual(retries, [False, True, False, False])
        self.assertEqual(data['voice_valid_utterances'], CONFIG.enrollment_min_utterances)

    def test_enrollment_wrong_words_prints_transcript_and_capture_metrics(self):
        engine = FakeEngine()
        engine.text = 'wrong words'
        with patch('builtins.print') as output:
            result = self.run_check(engine=engine, enrollment=True)
        self.assertEqual(result.fail_reason, 'wrong_words')
        lines = ' '.join(str(c.args[0]) for c in output.call_args_list if c.args)
        self.assertIn('wrong_words expected=', lines)
        self.assertIn(f"actual={engine.text!r}", lines)
        self.assertIn('capture_duration_s=', lines)
        self.assertIn('asr_input_duration_s=', lines)
        self.assertIn('speech_onset_in_capture_s=', lines)

    def test_enrollment_asr_padding_wider_than_authentication(self):
        asr_lengths, speaker_lengths = [], []

        class SizingEngine(FakeEngine):
            def transcribe(self, audio):
                asr_lengths.append(len(audio))
                return super().transcribe(audio)

            def embedding(self, audio):
                speaker_lengths.append(len(audio))
                return super().embedding(audio)

        with patch('c2_voice.lip_score', return_value={'score': .8, 'lag_ms': 10}):
            analyze_response(replace(capture(), response_start_t=100.5), sentence=Sentence(1, CHALLENGE_SENTENCES[0]),
                               expected_user='seif', gallery=gallery(), engine=SizingEngine(),
                               enrollment=False)
            analyze_response(replace(capture(), response_start_t=100.5), sentence=Sentence(1, CHALLENGE_SENTENCES[0]),
                               expected_user='seif', gallery=gallery(), engine=SizingEngine(),
                               enrollment=True)
        self.assertGreater(asr_lengths[1], asr_lengths[0])
        self.assertAlmostEqual(asr_lengths[1] - asr_lengths[0], .40 * 16000, delta=2)
        self.assertEqual(speaker_lengths[0], speaker_lengths[1])

    def test_authentication_wrong_words_does_not_print_enrollment_diagnostics(self):
        engine = FakeEngine()
        engine.text = 'wrong words'
        with patch('builtins.print') as output:
            result = self.run_check(engine=engine, enrollment=False)
        self.assertEqual(result.fail_reason, 'wrong_words')
        self.assertFalse(any('wrong_words expected=' in str(c) for c in output.call_args_list))

    def read_wav_pcm(self, path):
        with wave.open(str(path), 'rb') as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    def test_enroll_asr_debug_wav_roundtrip_and_report(self):
        base = capture()
        cap = replace(base, audio=pcm16_grid_float(base.audio))
        collector = {}
        sentence = Sentence(2, ENROLLMENT_SENTENCES[1])
        seen = []

        class TracingEngine(FakeEngine):
            def transcribe(self, audio):
                seen.append(np.asarray(audio, dtype=np.float32).copy())
                return 'partial transcript', 1.0

        with patch('c2_voice.lip_score', return_value={'score': .8, 'lag_ms': 10}):
            result, _ = analyze_response(cap, sentence=sentence, expected_user='seif', gallery={},
                                           engine=TracingEngine(), enrollment=True,
                                           asr_debug_collector=collector)
        self.assertEqual(result.fail_reason, 'wrong_words')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_enrollment_asr_debug(root, attempt_id='attempt0001', sentence=sentence,
                                        enrollment_retry=True, result=result, capture=cap,
                                        asr_debug=collector, model_name='small.en', device='cpu')
            report = json.loads((root / 'attempt0001' / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['expected_sentence'], sentence.text)
            self.assertEqual(report['sentence_id'], 2)
            self.assertTrue(report['retry'])
            self.assertEqual(report['actual_transcript'], 'partial transcript')
            self.assertEqual(report['wer'], result.wer)
            self.assertEqual(report['final_result_reason'], 'wrong_words')
            start, end = collector['asr_slice_start_sample'], collector['asr_slice_end_sample']
            self.assertEqual(report['asr_slice_start_sample'], start)
            self.assertEqual(report['asr_slice_end_sample'], end)
            np.testing.assert_array_equal(cap.audio[start:end], seen[0])
            pcm_asr = self.read_wav_pcm(root / 'attempt0001' / 'asr_input.wav')
            np.testing.assert_array_equal(pcm_asr.astype(np.float32) / 32768.0, seen[0])
            pcm_full = self.read_wav_pcm(root / 'attempt0001' / 'full_capture.wav')
            np.testing.assert_array_equal(pcm_full.astype(np.float32) / 32768.0, cap.audio)

    def test_enroll_asr_debug_null_vs_blank_transcript(self):
        cap = capture()
        sentence = Sentence(1, ENROLLMENT_SENTENCES[0])
        for text, expected in ((None, None), ('', '')):
            collector = {}
            engine = FakeEngine()
            if text is None:
                engine.transcribe = lambda _: (_ for _ in ()).throw(RuntimeError('asr down'))
            else:
                engine.text = ''
            with patch('c2_voice.lip_score', return_value={'score': .8, 'lag_ms': 10}):
                analyze_response(cap, sentence=sentence, expected_user='seif', gallery={},
                                 engine=engine, enrollment=True, asr_debug_collector=collector)
            with tempfile.TemporaryDirectory() as tmp:
                export_enrollment_asr_debug(Path(tmp), attempt_id=f'id_{expected}', sentence=sentence,
                                            enrollment_retry=False,
                                            result=C2Result(fail_reason='wrong_words'), capture=cap,
                                            asr_debug=collector, model_name='small.en', device='auto')
                report = json.loads((Path(tmp) / f'id_{expected}' / 'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['actual_transcript'], expected)
                if expected is None:
                    self.assertIsNone(report['wer'])

    def test_enroll_asr_debug_rejects_protected_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('attempt_logs', 'data'):
                with self.assertRaises(ValueError):
                    resolve_enroll_asr_debug_dir(Path(tmp) / name / 'enroll_debug')

    def test_pcm16_wav_matches_observed_float_audio(self):
        audio = pcm16_grid_float(np.arange(1600, dtype=np.float64) / 1600 - .5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 't.wav'
            write_mono_pcm16_wav(path, audio)
            pcm = self.read_wav_pcm(path)
            np.testing.assert_array_equal(pcm.astype(np.float32) / 32768.0, audio)

    @unittest.skipUnless((ASSETS / 'c2_fixture_ask_not.wav').is_file(), 'Run the public fixture benchmark first')
    def test_public_fixture_audio_and_vad(self):
        from c2_spike import read_audio, speech_mask
        audio = read_audio(ASSETS / 'c2_fixture_ask_not.wav')
        self.assertTrue(3 <= len(audio) / 16000 <= 5)
        mask, _ = speech_mask(audio)
        self.assertGreaterEqual(int(mask.sum()) * 30, 1500)


class EnrollmentHudTests(unittest.TestCase):
    def _hud_capture(self, *, chunk_at=None, finish_at, fail_start=False, wait_for_audio_ready=True):
        class FakeRecorder:
            def __init__(self, **kwargs):
                self.chunks = []
                self.done = threading.Event()
                self.speech_ms = 0
                self.start_t = None
                self.end_t = None
                self.ended_by_silence = False
                self.error = ''

            def start(self):
                if fail_start:
                    raise RuntimeError('mic unavailable')

            def stop(self):
                pass

            def samples(self):
                return np.empty(0, np.float32), np.empty(0, np.float64)

        recorder = FakeRecorder()
        frame = [0]

        def read_frame():
            frame[0] += 1
            if chunk_at is not None and frame[0] == chunk_at:
                recorder.chunks.append((100.0, np.zeros(480, np.int16)))
            if frame[0] >= finish_at:
                recorder.done.set()
            return True, np.zeros((48, 64, 3), np.uint8), frame[0], 100.0

        messages = []
        capture = capture_response(
            read_frame=read_frame,
            observe_frame=lambda image, captured_t: FaceObservation(captured_t, 1, .98, .02, 'seif', 7.5, .1),
            show_frame=lambda image, message: messages.append(message) or False,
            expected_user='seif',
            issued_t=99.0,
            issued_utc='issued',
            response_open_t=100.0,
            wait_for_audio_ready=wait_for_audio_ready,
            recorder_factory=lambda **kwargs: recorder,
            clock=lambda: 100.0,
        )
        return messages, capture

    def test_enrollment_hud_preparing_then_speak_now_after_first_chunk(self):
        messages, _ = self._hud_capture(chunk_at=2, finish_at=5)
        self.assertEqual(
            messages,
            ['Preparing microphone...', 'Speak now', 'Speak now', 'Speak now'],
        )

    def test_enrollment_hud_never_speak_now_without_valid_block(self):
        messages, _ = self._hud_capture(finish_at=3)
        self.assertEqual(messages, ['Preparing microphone...', 'Preparing microphone...'])

    def test_enrollment_hud_capture_error_on_startup_failure(self):
        messages, capture = self._hud_capture(finish_at=3, fail_start=True)
        self.assertEqual(messages, [])
        self.assertEqual(capture.fail_reason, 'capture_error')
        self.assertIn('mic unavailable', capture.error)

    def test_auth_capture_hud_never_enrollment_ready_text(self):
        messages, _ = self._hud_capture(chunk_at=2, finish_at=4, wait_for_audio_ready=False)
        self.assertEqual(messages, ['Read the sentence aloud.'] * 3)


if __name__ == '__main__':
    unittest.main()
