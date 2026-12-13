import unittest
from calibrate_c2_voice import summarize, suggested_separator, main


class CalibrationToolTests(unittest.TestCase):
    def test_gap_midpoint_and_overlap_no_suggestion(self):
        self.assertAlmostEqual(suggested_separator([.8,.9], [.1,.2])['value'], .5)
        self.assertIsNone(suggested_separator([.4,.9], [.3,.6])['value'])
        self.assertEqual(suggested_separator([], [.2])['reason'], 'insufficient_data')

    def test_missing_corpus_never_fabricates_measurements(self):
        with self.assertRaises(SystemExit) as error:
            main(['calibrate', '--corpus', '__no_such_c2_corpus__', '--out', '__must_not_exist__.json'])
        self.assertEqual(error.exception.code, 2)

    def test_requires_claimed_user_and_two_enrolled_friends(self):
        result = {'utterances': [], 'enrolled_people_with_5_quality_utterances': ['seif', 'friend1']}
        with self.assertRaisesRegex(ValueError, 'two friends'):
            summarize(result, claimed_user='seif')

    def test_held_out_data_and_per_utterance_wer_preserved(self):
        rows = [{'role': 'challenge', 'person': user, 'speaker_vs_claimed': score,
                 'wer': error, 'embedding': [123], 'lip_sync': {'score': lip}}
                for user, score, error, lip in [('seif',.8,0,.7), ('friend1',.2,.1,.6), ('friend2',.3,0,.65)]]
        result = {'utterances': rows, 'enrolled_people_with_5_quality_utterances': ['seif','friend1','friend2'],
                  'shift_controls': [{'score':.1}], 'mismatch_controls': [{'score':.2}]}
        report = summarize(result, claimed_user='seif')
        self.assertEqual(report['speaker_ranges']['genuine']['n'], 1)
        self.assertEqual(report['speaker_ranges']['other_people']['n'], 2)
        self.assertAlmostEqual(report['suggested_thresholds']['speaker_cosine']['value'], .55)
        self.assertEqual(report['utterances'][1]['wer'], .1)
        self.assertNotIn('embedding', report['utterances'][0])
        self.assertEqual(report['status'], 'OPERATING_POINT_NOT_CALIBRATED')


if __name__ == '__main__':
    unittest.main()
