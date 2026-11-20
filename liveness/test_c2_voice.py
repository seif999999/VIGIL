"""Synthetic C2 security gates; all file writes use TemporaryDirectory."""
from dataclasses import replace
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from c2_voice import (ASSETS, CHALLENGE_SENTENCES, ENROLLMENT_SENTENCES, CONFIG,
                      AudioRecorder, C2Result, FaceObservation, Sentence, SentencePicker,
                      VoiceCapture, analyze_response, capture_response,
                      collect_voice_enrollment, face_failure, normalize_text, voice_centroid, wer)


def vector(index=0):
    x = np.zeros(256, np.float32)
    x[index] = 1
    return x


def gallery():
    return {'identities': {'seif': {'voice_centroid': vector().tolist(), 'voice_valid_utterances': 5},
                           'friend': {'voice_centroid': vector(1).tolist(), 'voice_valid_utterances': 5}}}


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

    def test_random_pool_no_session_or_consecutive_user_repeats(self):
        picker, used = SentencePicker(), set()
        rng = random.Random(1)
        previous = picker.pick('seif', used, rng=rng)
        next_session = picker.pick('seif', set(), rng=rng)
        self.assertNotEqual(previous.id, next_session.id)
        picks = [previous.id] + [picker.pick('seif', used, rng=rng).id for _ in range(29)]
        self.assertEqual(len(set(picks)), 30)
        with self.assertRaises(ValueError):
            picker.pick('seif', used)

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
                       {'voice_centroid': [1, 0], 'voice_valid_utterances': 5}):
            with self.subTest(record=record):
                self.assertIsNone(voice_centroid(record))
                self.assertEqual(self.run_check(db={'identities': {'seif': record}}).fail_reason, 'no_voice_enrollment')

    def test_wrong_words_including_single_word_and_order(self):
        for text in ('wrong words', ' '.join(reversed(CHALLENGE_SENTENCES[0].split())),
                     CHALLENGE_SENTENCES[0].replace('morning', 'evening')):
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

    def test_enrollment_retry_five_valid_and_centroid(self):
        calls = []
        def utterance(sentence, enrollment):
            calls.append(sentence.id)
            good = sentence.id != 6
            return C2Result(passed=good, speech_ms=1800, wer=0 if good else 1,
                            fail_reason='' if good else 'wrong_words'), vector() if good else None
        data, reason = collect_voice_enrollment('seif', utterance)
        self.assertFalse(reason)
        self.assertEqual(data['voice_valid_utterances'], 5)
        self.assertEqual(calls.count(6), 3)
        self.assertIsNotNone(voice_centroid(data))

    def test_enrollment_failure_and_cancel_do_not_return_partial_data(self):
        for reason in ('wrong_words', 'cancelled'):
            calls = []
            def utterance(sentence, enrollment):
                calls.append(sentence.id)
                return C2Result(fail_reason=reason), None
            data, result_reason = collect_voice_enrollment('seif', utterance)
            self.assertIsNone(data)
            self.assertEqual(len(calls), 1 if reason == 'cancelled' else 18)

    def test_log_schema_includes_all_checks_and_no_raw_audio(self):
        fields = self.run_check().log_fields()
        for key in ('c2_sentence', 'c2_sentence_id', 'c2_asr_text', 'c2_wer', 'c2_speaker_score',
                    'c2_speaker_best_other', 'c2_speaker_best_other_score', 'c2_lipsync_score',
                    'c2_lipsync_lag_ms', 'c2_speech_ms', 'c2_timings_ms', 'c2_fail_reason',
                    'c2_decision', 'c2_pad_median', 'c2_l2_median'):
            self.assertIn(key, fields)
        self.assertNotIn('audio', fields)
        self.assertNotIn('embedding', fields)

    @unittest.skipUnless((ASSETS / 'c2_fixture_ask_not.wav').is_file(), 'Run the public fixture benchmark first')
    def test_public_fixture_audio_and_vad(self):
        from c2_spike import read_audio, speech_mask
        audio = read_audio(ASSETS / 'c2_fixture_ask_not.wav')
        self.assertTrue(3 <= len(audio) / 16000 <= 5)
        mask, _ = speech_mask(audio)
        self.assertGreaterEqual(int(mask.sum()) * 30, 1500)


if __name__ == '__main__':
    unittest.main()
