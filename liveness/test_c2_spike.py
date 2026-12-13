"""Offline Phase 0 checks. No real devices, auth logs, gallery or calibration writes."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import argparse
import contextlib
import io
import json
import wave
import cv2

import numpy as np

import c2_spike
from c2_spike import CHALLENGES, ENROLLMENT, lip_score, safe_out, speech_mask, unit, wer


class SpikeTests(unittest.TestCase):
    def test_sentence_pools_disjoint(self):
        self.assertEqual(len(CHALLENGES), 30)
        self.assertEqual(len(ENROLLMENT), 6)
        self.assertFalse(set(CHALLENGES) & set(ENROLLMENT))

    def test_wer_punctuation_and_numbers(self):
        self.assertEqual(wer('The train leaves at nine.', 'the train leaves at 9'), 0)
        self.assertEqual(wer('twenty five minutes', '25 minutes'), 0)

    def test_wer_order_and_missing_words(self):
        self.assertGreater(wer('the train leaves now', 'now leaves train the'), 0)
        self.assertEqual(wer('the train leaves now', ''), 1)

    def test_cosine_invalid_embeddings(self):
        with self.assertRaises(ValueError):
            unit([0, 0])
        with self.assertRaises(ValueError):
            unit([float('nan'), 1])
        self.assertAlmostEqual(float(unit([3, 4]) @ unit([3, 4])), 1, places=6)

    def test_silent_vad(self):
        mask, ms = speech_mask(np.zeros(16000, dtype=np.float32))
        self.assertFalse(mask.any())
        self.assertGreaterEqual(ms, 0)

    @staticmethod
    def tracks():
        from scipy.ndimage import gaussian_filter1d
        rng = np.random.default_rng(77)
        at = np.arange(16000 * 5) / 16000
        envelope = .08 + .06 * gaussian_filter1d(rng.random(500), 3)
        envelope_t = np.arange(500) / 100
        av = np.interp(at, envelope_t, envelope) * np.sin(2 * np.pi * 180 * at)
        mt = np.arange(.4, 4.6, 1 / 30)
        mv = np.interp(mt, envelope_t, envelope)
        return mt, mv, at, av

    def test_correlated_signal_and_known_delay(self):
        mt, mv, at, av = self.tracks()
        result = lip_score(mt, mv, at + .12, av)
        self.assertGreater(result['score'], .95)
        self.assertLessEqual(abs(result['lag_ms'] - 120), 20)

    def test_shifted_audio_negative_control(self):
        mt, mv, at, av = self.tracks()
        genuine = lip_score(mt, mv, at, av)
        mismatch = lip_score(mt, mv, at + .7, av)
        self.assertGreater(genuine['score'] - mismatch['score'], .2)

    def test_flat_or_missing_face_invalid(self):
        mt, mv, at, av = self.tracks()
        self.assertIsNone(lip_score(mt, mv * 0, at, av)['score'])
        mv[20:40] = np.nan
        self.assertIsNone(lip_score(mt, mv, at, av)['score'])

    def test_camera_gap_invalid(self):
        mt, mv, at, av = self.tracks()
        keep = (mt < 2) | (mt > 2.6)
        self.assertIsNone(lip_score(mt[keep], mv[keep], at, av)['score'])

    def test_output_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            self.assertEqual(safe_out(base / 'spike'), base / 'spike')
            with self.assertRaises(ValueError):
                safe_out(base / 'attempt_logs' / 'test')
            with self.assertRaises(ValueError):
                safe_out(base / 'data' / 'identity_calibration' / 'test')
            self.assertFalse((base / 'attempt_logs').exists())
            self.assertFalse((base / 'data').exists())

    def test_analysis_held_out_scores_and_distinct_enrollment(self):
        # Tiny on-disk corpus exercises analysis and score serialization without
        # devices/models or any real biometric/log/calibration directories.
        class FakeModels:
            def __init__(self, *args, **kwargs):
                self.current = 0
            def transcribe(self, audio):
                return 'test words', 1.0
            def embedding(self, audio):
                self.current += 1
                vector = [1, 0] if self.current <= 6 else [0, 1]
                return unit(vector), .1, .2
            def mouth(self, frame):
                return .05, 1, .1, .1
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            specs = [('seif', 'enroll', i) for i in range(1, 6)]
            specs += [('seif', 'challenge', 1), ('friend1', 'challenge', 1)]
            for index, (person, role, sentence_id) in enumerate(specs):
                stem = base / f'{index:02d}'
                with wave.open(str(stem.with_suffix('.wav')), 'wb') as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    wav.writeframes(np.zeros(32000, dtype='<i2').tobytes())
                writer = cv2.VideoWriter(str(stem.with_suffix('.avi')),
                                         cv2.VideoWriter_fourcc(*'MJPG'), 30, (32, 32))
                self.assertTrue(writer.isOpened())
                for _ in range(60):
                    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
                writer.release()
                capture = {'schema': 'c2_spike_capture_v1', 'id': str(index),
                           'person': person, 'role': role, 'sentence_id': sentence_id,
                           'target': 'test words', 'audio': stem.with_suffix('.wav').name,
                           'video': stem.with_suffix('.avi').name,
                           'audio_blocks': [{'t': 100, 'n': 32000}], 'audio_statuses': [],
                           'frames': [{'t': 100 + i / 30} for i in range(60)]}
                stem.with_suffix('.json').write_text(json.dumps(capture))
            args = argparse.Namespace(out=base, assets=base, device='cpu', claimed_user='seif')
            with patch.object(c2_spike, 'Models', FakeModels), patch.object(
                    c2_spike, 'speech_mask', return_value=(np.ones(66, dtype=bool), .1)), contextlib.redirect_stdout(io.StringIO()):
                c2_spike.analyze(args)
                result = json.loads((base / 'results.json').read_text())
                self.assertEqual(result['ranges']['genuine_speaker']['n'], 1)
                self.assertAlmostEqual(result['ranges']['genuine_speaker']['median'], 1)
                self.assertAlmostEqual(result['ranges']['other_person_speaker']['median'], 0)
                self.assertEqual(result['enrolled_people_with_5_quality_utterances'], ['seif'])
                self.assertTrue(all('speaker_vs_claimed' not in r for r in result['utterances'] if r['role'] == 'enroll'))
                # Five copies of a single sentence do not make valid enrollment.
                for path in sorted(base.glob('0[0-4].json')):
                    c = json.loads(path.read_text())
                    c['sentence_id'] = 1
                    path.write_text(json.dumps(c))
                c2_spike.analyze(args)
                result = json.loads((base / 'results.json').read_text())
                self.assertEqual(result['enrolled_people_with_5_quality_utterances'], [])
                self.assertIsNone(result['ranges']['genuine_speaker'])


if __name__ == '__main__':
    unittest.main()
