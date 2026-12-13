"""Full-attempt counterfactual routing with recorded challenges only."""
from copy import deepcopy
from dataclasses import replace
import unittest

from replay_variants import Variant, replay_attempt
from research_e2e_pad import eval_from_observation


def evidence(mode='random', pre=.999, post=.97, c1=True, c2=None):
    frames, events = [], []
    for index, score in enumerate((pre, post) if mode != 'voice_only' and c1 is True else (pre,)):
        t0 = 100. + index * 20
        rows = []
        for i in range(6):
            row = eval_from_observation(face_decision='FACE_OK', fasnet_native_class='REAL',
                fasnet_real_score_avg=score, fasnet_spoof_score_combined=1-score, fasnet_error=None)
            row.update(window_id=t0, perf_t=t0+i, frame_seq=index*6+i,
                       identity_usable=True, facenet_diag=dict(l2=5., cand='person',
                       frame_seq=index*6+i, crop_sha256_12=f'{index}-{i}'))
            rows.append(row)
        frames.extend(rows)
        events.extend([dict(event='window_open', window_id=t0),
            dict(event='window_close', window_id=t0, post_challenge1=bool(index),
                 n_frames=6, expected_identity='person' if index else None,
                 decision='ACCEPT', reason='post_c1_pad_real_and_match')])
    if c1 is not None and mode != 'voice_only':
        events.append(dict(event='c1_result', passed=c1, fail_reason='NONE' if c1 else 'WRONG_DIRECTION',
                           expected_identity='person'))
    if c2 is not None:
        events.extend([dict(event='c2_sentence_issued', expected_identity='person'),
                       dict(event='c2_result', passed=c2, fail_reason='' if c2 else 'words_mismatch')])
    return dict(complete=True, mode=mode, thresholds={}), frames, events


class FullAttemptReplayTests(unittest.TestCase):
    def test_post_c1_pad_threshold_is_redecided(self):
        data = evidence()
        self.assertEqual(replay_attempt(*data, Variant()), ('DENY', 'post_c1_still_uncertain'))
        self.assertEqual(replay_attempt(*data, replace(Variant(), pad_real_min=.95)),
                         ('ACCEPT', 'post_c1_pad_real_and_match'))

    def test_post_c1_continuity_is_redecided(self):
        meta, frames, events = evidence(post=.999)
        for row in frames[6:]:
            row['facenet_diag']['crop_sha256_12'] = 'duplicate'
        self.assertEqual(replay_attempt(meta, frames, events, Variant())[0], 'DENY')
        self.assertEqual(replay_attempt(meta, frames, events, replace(Variant(), continuity='off'))[0], 'ACCEPT')

    def test_post_c1_identity_threshold_and_window(self):
        data = evidence(post=.999)
        for row in data[1][6:]:
            row['facenet_diag']['l2'] = 7.2
        self.assertEqual(replay_attempt(*data, Variant())[0], 'DENY')
        self.assertEqual(replay_attempt(*data, replace(Variant(), l2_match=7.5))[0], 'ACCEPT')
        data = evidence(post=.999)
        for row in data[1][10:]:
            row['fasnet_real_score_avg'] = .1
            row['fasnet_spoof_score_combined'] = .9
        # Short window's continuity is deliberately off to isolate selected scores.
        self.assertEqual(replay_attempt(*data, replace(Variant(), continuity='off', window_s=3.))[0], 'ACCEPT')

    def test_pre_hard_deny_cannot_be_overturned(self):
        self.assertEqual(replay_attempt(*evidence(pre=.01, post=.999), Variant()),
                         ('DENY', 'pre_c1_pad_spoof'))

    def test_random_requires_recorded_c1_even_when_confident(self):
        self.assertEqual(replay_attempt(*evidence(c1=None), Variant())[0], 'not_evaluable_challenge_not_run')
        self.assertEqual(replay_attempt(*evidence(c1=False), Variant()), ('DENY', 'challenge1_failed:WRONG_DIRECTION'))

    def test_voice_requires_c2_and_keeps_failure_reason(self):
        for passed, expected in ((True, ('ACCEPT', 'challenge2_passed')), (False, ('DENY', 'words_mismatch'))):
            self.assertEqual(replay_attempt(*evidence(mode='voice_only', c2=passed), Variant()), expected)
        self.assertEqual(replay_attempt(*evidence(mode='voice_only'), Variant())[0], 'not_evaluable_challenge_not_run')

    def test_voice_hard_deny_runs_c2_but_stays_deny(self):
        self.assertEqual(replay_attempt(*evidence(mode='voice_only', pre=.01, c2=True), Variant()),
                         ('DENY', 'pre_c2_hard_deny:pad_spoof'))

    def test_continuity_off_reveals_unrun_challenge(self):
        data = evidence(mode='voice_only')
        for row in data[1]:
            row['facenet_diag']['crop_sha256_12'] = 'duplicate'
        # 12-09: S3 now runs C2 after a face hard deny (evidence only), so an attempt
        # recorded without C2 is not evaluable instead of a pre-voice DENY.
        self.assertEqual(replay_attempt(*data, Variant())[0], 'not_evaluable_challenge_not_run')
        self.assertEqual(replay_attempt(*data, replace(Variant(), continuity='off'))[0], 'not_evaluable_challenge_not_run')

    def test_changed_challenge_identity_is_unreproducible(self):
        data = evidence(mode='voice_only', c2=True)
        data[2][-2]['expected_identity'] = 'other'
        self.assertEqual(replay_attempt(*data, Variant())[1], 'changed_c2_identity_binding')


if __name__ == '__main__':
    unittest.main()
