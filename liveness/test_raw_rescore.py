"""Synthetic offline checks; no model, camera, gallery writes, or hardware."""
import csv
import contextlib
import gzip
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import raw_rescore as raw


def frame(t, pad=.9, distance=7., error=''):
    return dict(perf_t=t, pad_v2=pad, claimed_l2=distance, error=error)


class WindowTests(unittest.TestCase):
    def test_half_open_exact_duration_and_reducers(self):
        w = raw.window_scores([frame(9, 0, 0), frame(10, .8, 6), frame(10.5, 1, 8),
                               frame(11, 0, 99)], 10, 15, 1)
        self.assertEqual(w['n_frames'], 2)
        self.assertAlmostEqual(w['pad'], .9)
        self.assertEqual(w['l2'], 7)

    def test_missing_modalities_reduce_independently(self):
        w = raw.window_scores([frame(0, None, 6), frame(.5, .8, None)], 0, 1, 1)
        self.assertEqual((w['pad'], w['l2'], w['n_pad'], w['n_identity']), (.8, 6., 1, 1))

    def test_short_and_missing_jpeg_are_not_evaluable(self):
        self.assertEqual(raw.window_scores([frame(0)], 0, .9, 1)['status'], 'not_evaluable')
        self.assertEqual(raw.window_scores([frame(0, error='missing_jpeg')], 0, 1, 1)['status'], 'not_evaluable')

    def test_no_face_is_observed_rejection_not_missing_counterfactual(self):
        w = raw.window_scores([frame(0, None, None)], 0, 1, 1)
        self.assertEqual(raw.combine('passive', [w], .5, 9)[0], 'DENY')

    def test_no_restart_rescue_and_post_window(self):
        events = [dict(event='window_open', perf_t=0), dict(event='window_open', perf_t=1),
                  dict(event='window_close', perf_t=6, post_challenge1=False),
                  dict(event='c1_result', perf_t=7, step_results=[dict(outcome='pass')]),
                  dict(event='window_open', perf_t=8),
                  dict(event='window_close', perf_t=13, post_challenge1=True)]
        rows = [frame(0, .1), frame(1, .99), frame(8, .95)]
        windows, c1, c2 = raw.attempt_evidence(dict(mode='random'), events, rows, 1, dict(complete=True))
        self.assertEqual([w['start'] for w in windows], [0, 8])
        self.assertEqual(windows[0]['pad'], .1)
        self.assertTrue(c1)
        self.assertIsNone(c2)


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.ok = dict(status='ok', pad=.9, l2=7)

    def test_pad_inclusive_l2_exclusive(self):
        self.assertEqual(raw.combine('passive', [self.ok], .9, 7)[0], 'DENY')
        self.assertEqual(raw.combine('passive', [self.ok], .9, 7.25)[0], 'ACCEPT')

    def test_s2_requires_both_windows_and_recorded_steps(self):
        bad = dict(self.ok, pad=.1)
        self.assertEqual(raw.combine('random', [self.ok, bad], .5, 9, True)[0], 'DENY')
        self.assertEqual(raw.combine('random', [self.ok, self.ok], .5, 9, True)[0], 'ACCEPT')
        self.assertEqual(raw.combine('random', [], .5, 9, False)[0], 'DENY')
        self.assertEqual(raw.combine('random', [self.ok], .5, 9)[0], 'not_evaluable')
        self.assertEqual(raw.combine('random', [self.ok], .5, 9, True)[0], 'not_evaluable')

    def test_c1_steps_not_live_diagnostic_result(self):
        events = [dict(event='c1_result', perf_t=7, passed=False, step_results=[dict(outcome='pass')])]
        self.assertTrue(raw.attempt_evidence(dict(mode='random'), events, [], 1, {})[1])

    def test_s3_never_fabricates_missing_challenge(self):
        self.assertEqual(raw.combine('voice_only', [self.ok], .99, 6)[0], 'not_evaluable')
        self.assertEqual(raw.combine('voice_only', [self.ok], .5, 9, c2=False)[0], 'DENY')
        self.assertEqual(raw.combine('voice_only', [self.ok], .5, 9, c2=True)[0], 'ACCEPT')

    def test_incomplete_evidence_does_not_become_attack_rejection(self):
        m = raw.metrics(['ACCEPT', 'DENY', 'not_evaluable', 'INCOMPLETE'], False)
        self.assertEqual((m['n'], m['not_evaluable'], m['rate']), (2, 2, .5))

    def test_injection_and_impostors_are_not_presentation_apcer(self):
        self.assertEqual(raw.metrics(['ACCEPT'], False, 'unenrolled')['metric'], 'impostor_FAR')
        self.assertEqual(raw.metrics(['ACCEPT'], False, 'inject_replay', 'injection')['metric'], 'injection_acceptance')


class OperatingPointTests(unittest.TestCase):
    def candidate(self, rejected, pad=.9, l2=9, n=10, missing=0):
        return dict(rejected=rejected, t_pad=pad, t_l2=l2, n=n, not_evaluable=missing)

    def test_never_exceeds_target(self):
        candidates = [self.candidate(i) for i in range(4)]
        self.assertEqual(raw.operating_point(candidates, .1)['rejected'], 1)
        self.assertEqual(raw.operating_point(candidates, .2)['rejected'], 2)

    def test_ties_do_not_use_attack_performance(self):
        options = [self.candidate(1, .8, 6), self.candidate(1, .9, 9), self.candidate(1, .9, 8)]
        self.assertEqual(raw.operating_point(options, .1), options[-1])

    def test_infeasible_missing_and_zero_denominators(self):
        self.assertIsNone(raw.operating_point([self.candidate(3)], .2))
        self.assertIsNone(raw.operating_point([self.candidate(0, missing=1)], .2))
        self.assertIsNone(raw.operating_point([self.candidate(0, n=0)], .2))
        self.assertEqual(raw.wilson(0, 0), (None, None, None))
        self.assertAlmostEqual(raw.wilson(0, 10)[2], .2775327998628892)

    def test_streamed_sweep_and_cohort_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sessions = {}
            for sid, attack, participant in [('g', 'none', 'seif'), ('a', 'print', 'seif'),
                                              ('d', 'none', 'dryrun'), ('i', 'inject_replay', '')]:
                sessions[sid] = dict(mode='passive', final_decision='ACCEPT', labels=dict(
                    participant=participant, attack_type=attack, condition='baseline'))
            evidence = {(sid, 1): ([dict(status='ok', pad=.8, l2=7)], None, None) for sid in sessions}
            with patch.object(raw, 'WINDOWS', (1,)), patch.object(raw, 'PAD_GRID', (.5, .9)), \
                    patch.object(raw, 'L2_GRID', (7., 9.)), patch.object(raw, 'plot_det'):
                raw.analyze(sessions, evidence, out)
            with gzip.open(out / 'decisions.csv.gz', 'rt') as f:
                decisions = list(csv.DictReader(f))
            self.assertEqual(len(decisions), 16)
            self.assertEqual(sum(d['decision'] == 'ACCEPT' for d in decisions), 4)
            with gzip.open(out / 'summary.csv.gz', 'rt') as f:
                summary = list(csv.DictReader(f))
            self.assertEqual({r['cohort'] for r in summary}, {'main', 'dryrun'})
            self.assertEqual({r['source'] for r in summary}, {'robot', 'injection'})


class InputTests(unittest.TestCase):
    def test_claim_rule_before_and_after_reenrollment(self):
        s = dict(start_utc='2026-12-07T11:20:00', labels=dict(participant='seif'), matched_id='seif')
        event = dict(event='c1_result', expected_identity='p2')
        self.assertEqual(raw.claimed_identity(s, [event], '2026-12-07T11:21:00')[0], 'p2')
        self.assertEqual(raw.claimed_identity(s, [event], '2026-12-07T11:19:00')[0], 'seif6')
        self.assertEqual(raw.claimed_identity(s, [], '2026-12-07T11:21:00')[0], 'seif')

    def test_discovery_deduplicates_and_applies_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'logs').mkdir()
            sid = 'd91db2a1abc'
            row = dict(session_id=sid, mode='passive', final_decision='DENY', labels=dict(attack_type='replay'))
            path = root / 'logs/sessions_20261207_corrected.jsonl'
            path.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, final_decision='INCOMPLETE')))
            (root / 'label_corrections.txt').write_text('d91db2a1 replay -> print')
            sessions, _, _ = raw.discover(root)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[sid]['final_decision'], 'DENY')
            self.assertEqual(sessions[sid]['labels']['attack_type'], 'print')

    def test_process_check_fails_closed(self):
        with patch.object(raw.subprocess, 'run', return_value=type('Result', (), dict(
                returncode=1, stdout='', stderr='ERROR: Access denied'))):
            with self.assertRaisesRegex(RuntimeError, 'tasklist failed'):
                raw.wait_for_idle()

    def test_competing_job_polls_at_sixty_seconds(self):
        from types import SimpleNamespace
        results = [SimpleNamespace(returncode=0, stdout='python.exe', stderr=''),
                   SimpleNamespace(returncode=0, stdout=json.dumps([
                       dict(ProcessId=123456789, CommandLine='python inject_batch.py')]), stderr=''),
                   SimpleNamespace(returncode=0, stdout='No tasks are running', stderr='')]
        with patch.object(raw.subprocess, 'run', side_effect=results), patch.object(raw.time, 'sleep') as sleep, \
                contextlib.redirect_stdout(io.StringIO()):
            raw.wait_for_idle()
        sleep.assert_called_once_with(60)

    def test_cache_skips_scored_records_and_invalidates_changed_claim(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'frames').mkdir()
            (root / 'cache').mkdir()
            (root / 'frames/000000.jpg').write_bytes(b'synthetic')
            (root / 'frames.csv').write_text('frame_idx,perf_t,phase\n0,0,COLLECTING_PAD\n')
            (root / 'meta.json').write_text('{}')
            calls = []
            def score(path, claim):
                calls.append(claim)
                return dict.fromkeys(raw.FRAME_FIELDS, '')
            model = SimpleNamespace(score=score)
            for claim in ('seif6', 'seif6', 'seif'):
                raw.score_record(root, dict(session_id='s'), claim, root / 'cache', model, {})
            self.assertEqual(calls, ['seif6', 'seif'])


class RawModelContractTests(unittest.TestCase):
    def test_largest_face_native_crops_single_v2_and_no_quality_veto(self):
        import cv2
        import numpy as np
        from types import SimpleNamespace
        from research_facenet_scrfd_align import FACENET_5PT_TMPL_160
        model = raw.RawModels.__new__(raw.RawModels)
        model.np, model.cv2, model.template = np, cv2, FACENET_5PT_TMPL_160
        # One-pixel eye separation and strongly asymmetric geometry: no empirical pose gate.
        pts = np.array([[11, 12], [12, 12], [20, 15], [11, 20], [20, 20]], np.float32)
        model.detector = SimpleNamespace(detect=lambda *a, **k: (
            np.array([[0, 0, 8, 8, .9], [1, 1, 31, 31, .8]]), np.array([pts, pts])))
        crops = []
        def crop(image, xywh, scale, w, h):
            crops.append((xywh, scale, w, h))
            return np.zeros((h, w, 3), np.uint8)
        model.crop = crop
        model.gallery = {'seif6': np.full((1, 128), .2), 'other': np.full((1, 128), .3)}
        model.forward = lambda name, batch: (np.full(128, .1) if name == 'facenet'
                                            else np.array([.1, .8, .1]) if name == 'v2'
                                            else np.array([.4, .2, .4]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.jpg'
            cv2.imwrite(str(path), np.zeros((40, 40, 3), np.uint8))
            row = model.score(path, 'seif6')
        self.assertEqual(row['face_count'], 2)
        self.assertEqual(crops, [((1, 1, 30, 30), 2.7, 80, 80), ((1, 1, 30, 30), 4., 80, 80)])
        self.assertAlmostEqual(row['pad_v2'], .8)
        self.assertAlmostEqual(row['pad_v1se'], .2)
        self.assertAlmostEqual(row['pad_ensemble'], .5)
        self.assertLess(row['embedding_norm'], 2)
        self.assertAlmostEqual(row['claimed_l2'], .1 * math.sqrt(128))
        self.assertEqual(row['best_identity'], 'seif6')
        self.assertEqual(row['error'], '')


class OfflineCliTests(unittest.TestCase):
    def test_synthetic_cli_writes_all_outputs_and_pngs_without_models(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / 'records/s'
            record.mkdir(parents=True)
            (record / 'frames').mkdir()
            (root / 'logs').mkdir()
            (root / 'gallery.json').write_text('{}')
            (record / 'meta.json').write_text(json.dumps(dict(complete=True)))
            events = [dict(event='window_open', window_id=0, perf_t=0),
                      dict(event='window_close', window_id=0, perf_t=5, post_challenge1=False)]
            (record / 'events.jsonl').write_text('\n'.join(map(json.dumps, events)))
            (record / 'per_frame.jsonl').write_text('')
            (record / 'frames.csv').write_text('frame_idx,perf_t,phase\n0,0.1,COLLECTING_PAD\n')
            session = dict(session_id='s', mode='passive', start_utc='2026-12-07T12:00:00+00:00',
                           final_decision='ACCEPT', matched_id='seif6', labels=dict(
                               participant='seif', attack_type='none', condition='baseline'))
            (root / 'logs/sessions_20261207_corrected.jsonl').write_text(json.dumps(session))
            calls = []
            def factory(path):
                calls.append('models')
                self.assertEqual(calls[0], 'guard')
                return SimpleNamespace(paths={})
            rows = [dict.fromkeys(raw.FRAME_FIELDS, '')]
            rows[0].update(session_id='s', frame_idx=0, perf_t=.1, pad_v2=.9, claimed_l2=7)
            with patch.object(raw, 'PAD_GRID', (.5, .99)), patch.object(raw, 'L2_GRID', (7., 9.)), \
                    patch.object(raw, 'wait_for_idle', side_effect=lambda: calls.append('guard')), \
                    patch.object(raw, 'RawModels', side_effect=factory), \
                    patch.object(raw, 'score_record', return_value=rows), contextlib.redirect_stdout(io.StringIO()):
                raw.main(['--dataset', str(root), '--gallery', str(root / 'gallery.json')])
            out = root / 'raw_rescore'
            self.assertEqual(json.loads((out / 'manifest.json').read_text())['status'], 'complete')
            for name in ('frames_raw.csv', 'windows_raw.csv', 'live_windows_raw.csv', 'decisions.csv.gz',
                         'summary.csv.gz', 'operating_points.csv', 'operating_point_metrics.csv',
                         'live_summary.csv', 'det.csv', 'coverage.csv'):
                self.assertTrue((out / name).is_file(), name)
            for mode in raw.MODES:
                self.assertEqual((out / f'det_{mode}.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            self.assertFalse((out / '.heavy.lock').exists())


if __name__ == '__main__':
    unittest.main()
