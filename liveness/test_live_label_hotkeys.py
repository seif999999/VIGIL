"""Robot-free label hotkey and write-time logging regressions."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import live_research_e2e_auth as r
from attempt_logger import AttemptLogger, validate_label
from attempt_telemetry import AttemptTelemetry
from research_recording import AttemptRecorder
from session_research_log import ATTACK_TYPES, default_session_logger_from_args, labels_from_args


class LiveLabelHotkeyTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(label='PRINT', attack_type='print', participant='p1',
                                    condition='dim', attempt_log_dir=None)
        self.a = r.AttemptState()
        r._init_attempt_session(self.a)
        self.a.log = Mock()
        p = patch.object(r, 'e2e_print')
        self.output = p.start()
        self.addCleanup(p.stop)

    def test_all_ten_mappings(self):
        expected = [('REAL', 'control_wrong_sentence'), ('REAL', 'none'),
                    ('PRINT', 'print'), ('MOVING_PRINT', 'moving_print'),
                    ('SCREEN', 'replay'), ('SCREEN', 'head_turn_replay'),
                    ('PRINT', 'head_turn_replay'), ('PRINT', 'photo_live_reader'),
                    ('SCREEN', 'replay_voice'), ('REAL', 'control_wrong_direction')]
        for digit, (label, attack) in enumerate(expected):
            with self.subTest(digit=digit):
                self.assertTrue(r._try_label_key(ord(str(digit)), self.args, self.a))
                self.assertEqual((self.args.label, self.args.attack_type), (label, attack))
                self.assertEqual(validate_label(label), label)
                self.assertIn(attack, ATTACK_TYPES)
                self.assertEqual(labels_from_args(self.args).participant, 'p1')
        self.assertEqual(self.a.log.call_count, 10)
        self.assertEqual(self.output.call_count, 10)

    def test_other_keys_and_startup_values_unchanged(self):
        for key in [-1, 27] + list(map(ord, 'rRdDcCeEqQx/')):
            with self.subTest(key=key):
                self.assertFalse(r._try_label_key(key, self.args, self.a))
        self.assertEqual((self.args.label, self.args.attack_type), ('PRINT', 'print'))
        self.a.log.assert_not_called()

    def test_invalid_preset_is_atomic(self):
        for preset in [('REAL', 'invalid'), ('invalid', 'none')]:
            with patch.dict(r.LABEL_PRESETS, {'1': preset}):
                with self.assertRaises(ValueError):
                    r._try_label_key(ord('1'), self.args, self.a)
            self.assertEqual((self.args.label, self.args.attack_type), ('PRINT', 'print'))

    def test_write_time_labels_and_reset_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.args.attempt_log_dir = root/'logs'
            a = self.a
            a.session_logger = default_session_logger_from_args(self.args)
            a.telemetry = AttemptTelemetry(label=self.args.label, logger=AttemptLogger(root/'logs'))
            rec = AttemptRecorder(root/'records', a, labels=labels_from_args(self.args),
                                  thresholds={}, camera_source='synthetic')
            a.recorder = rec
            try:
                first = a.session_id
                a.telemetry.start(a)
                rec.frame(np.zeros((32, 40, 3), dtype=np.uint8))
                r._try_label_key(ord('4'), self.args, a)
                r._try_label_key(ord('7'), self.args, a)
                a.phase = r.E2EPhase.DENY
                a.last_decision = r.E2EDecision.DENY
                a.last_reason = 'test'
                r._mark_session_final_decision(a)
                a.telemetry.ensure_finished(a)
                r._flush_session_jsonl(a, final_decision='DENY', reason='test')
                r._reset_attempt(a, r.FrozenPadWindowBuffer())
                second = a.session_id
                r._try_label_key(ord('8'), self.args, a)
                r._reset_attempt(a, r.FrozenPadWindowBuffer())
            finally:
                rec.close(timeout=10)
            self.assertFalse(rec.worker.is_alive())
            with next((root/'logs').glob('attempts_*.csv')).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row['scenario_label'] for row in rows], ['PRINT', 'SCREEN'])
            sessions = [json.loads(line) for line in next((root/'logs').glob('sessions_*.jsonl')).read_text().splitlines()]
            for sid, label, attack in [(first, 'PRINT', 'photo_live_reader'), (second, 'SCREEN', 'replay_voice')]:
                row = next(row for row in sessions if row['session_id'] == sid)
                meta = json.loads((root/'records'/sid/'meta.json').read_text())
                self.assertEqual(row['labels'], meta['labels'])
                self.assertEqual(meta['labels']['scenario_label'], label)
                self.assertEqual(meta['labels']['attack_type'], attack)
                self.assertEqual(meta['labels']['condition'], 'dim')
            events = [json.loads(line) for line in (root/'records'/first/'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['attack_type'] for e in events if e['event'] == 'label_change'], ['replay', 'photo_live_reader'])

    def test_popup_digits_are_plain_text(self):
        keys = iter(map(ord, 'Seif0123456789\r'))
        cap = Mock()
        cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        with patch.object(r.cv2, 'imshow'), patch.object(r, 'preview_window_closed', return_value=False), patch.object(r, '_try_label_key') as hotkey:
            name = r.prompt_live_enroll_name_on_window(cap=cap, window='test', existing_names=set(),
                poll_key=lambda ms: next(keys), interrupt_check=lambda: False)
        self.assertEqual(name, 'Seif0123456789')
        hotkey.assert_not_called()
        self.assertEqual((self.args.label, self.args.attack_type), ('PRINT', 'print'))

    def test_hud_current_label(self):
        r._try_label_key(ord('5'), self.args, self.a)
        with patch.object(r, '_put') as put:
            r._draw_current_label(np.zeros((480, 640, 3), dtype=np.uint8), labels_from_args(self.args))
        self.assertEqual(put.call_args.args[1], 'LABEL: SCREEN / head_turn_replay  | done: 0')


if __name__ == '__main__':
    unittest.main()
