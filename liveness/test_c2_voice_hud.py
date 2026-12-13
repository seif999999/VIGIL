import unittest
from unittest.mock import patch
import numpy as np
from c2_voice import CHALLENGE_SENTENCES, ENROLLMENT_SENTENCES
from research_e2e_hud import (C2_REASON_MESSAGES, draw_c2_prompt,
                              hud_mode_display_label, plain_language_reason)
from research_e2e_decision import E2EPhase


class C2HudTests(unittest.TestCase):
    def test_every_sentence_fits_and_is_rendered_in_full(self):
        for text in (*CHALLENGE_SENTENCES, *ENROLLMENT_SENTENCES):
            frame = np.zeros((480,640,3), np.uint8)
            with patch('cv2.putText') as put:
                draw_c2_prompt(frame, sentence=text, message='Read the sentence aloud.')
            rendered = ' '.join(call.args[1] for call in put.call_args_list[2:])
            self.assertEqual(rendered, text)
            for call in put.call_args_list[2:]:
                self.assertLess(call.args[2][1], 480)

    def test_existing_mode_labels_and_new_mode(self):
        self.assertEqual(hud_mode_display_label('passive'), 'PASSIVE')
        self.assertEqual(hud_mode_display_label('fixed'), 'FIXED C1')
        self.assertEqual(hud_mode_display_label('random'), 'RANDOM C1')
        self.assertEqual(hud_mode_display_label('random_voice'), 'RANDOM C1 + VOICE')

    def test_new_reasons_english_and_explicit(self):
        for code, message in C2_REASON_MESSAGES.items():
            self.assertEqual(plain_language_reason(reason=code, phase=E2EPhase.DENY,
                                                   face_count=1, face_decision='FACE_OK'), message)
            self.assertTrue(message.isascii())

    @staticmethod
    def _speak_now_overlay_puts(put_calls):
        white = []
        for call in put_calls:
            text = call.args[1]
            if text != 'Speak now':
                continue
            color = call.kwargs.get('color', call.args[5] if len(call.args) > 5 else None)
            if color == (255, 255, 255):
                white.append(call)
        return white

    def test_enrollment_speak_now_large_centered_both_resolutions(self):
        import cv2

        sentence = 'The quick brown fox jumps over the lazy dog.'
        for h, w in ((480, 640), (720, 1280)):
            frame = np.full((h, w, 3), 180, np.uint8)
            with patch('cv2.putText') as put:
                draw_c2_prompt(
                    frame,
                    sentence=sentence,
                    message='Speak now',
                    enrollment=True,
                    enrollment_progress=(2, 5),
                )
            overlay_puts = self._speak_now_overlay_puts(put.call_args_list)
            self.assertEqual(len(overlay_puts), 1)
            call = overlay_puts[0]
            scale = call.args[4]
            thickness = call.args[6]
            self.assertGreaterEqual(scale, 0.5)
            self.assertGreaterEqual(thickness, 2)
            (tw, th), baseline = cv2.getTextSize(
                'Speak now', cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
            )
            self.assertAlmostEqual(th, h * 0.09, delta=h * 0.02)
            pos = call.args[2]
            self.assertAlmostEqual(pos[0] + tw / 2, w / 2, delta=2)
            cy = pos[1] - (th - baseline) / 2
            self.assertAlmostEqual(cy, h / 2, delta=max(8, h * 0.02))
            panel_msgs = [
                c for c in put.call_args_list
                if c.args[1] == 'Speak now' and c.args[2] == (20, 78)
            ]
            self.assertEqual(panel_msgs, [])

    def test_enrollment_speak_now_sentence_still_in_panel(self):
        sentence = 'Alpha bravo charlie delta.'
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch('cv2.putText') as put:
            draw_c2_prompt(
                frame,
                sentence=sentence,
                message='Speak now',
                enrollment=True,
                enrollment_progress=(1, 3),
            )
        panel_lines = [
            c for c in put.call_args_list
            if c.args[2][0] == 20 and c.args[2][1] >= 120
        ]
        rendered = ' '.join(c.args[1] for c in panel_lines)
        self.assertEqual(rendered, sentence)
        titles = [c for c in put.call_args_list if 'VOICE ENROLLMENT' in c.args[1]]
        self.assertTrue(titles)
        self.assertIn('1/3', titles[0].args[1])

    def test_enrollment_non_ready_keeps_panel_message_only(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch('cv2.putText') as put:
            draw_c2_prompt(
                frame,
                sentence='One two three.',
                message='Read the sentence aloud.',
                enrollment=True,
                enrollment_progress=(1, 3),
            )
        overlay = self._speak_now_overlay_puts(put.call_args_list)
        self.assertEqual(overlay, [])
        panel = [c for c in put.call_args_list if c.args[1] == 'Read the sentence aloud.']
        self.assertEqual(len(panel), 1)
        self.assertEqual(panel[0].args[2], (20, 78))
        self.assertAlmostEqual(panel[0].args[4], 0.45)

    def test_authentication_speak_now_large_centered_overlay(self):
        import cv2

        sentence = 'Auth sentence here.'
        frame = np.full((480, 640, 3), 180, np.uint8)
        with patch('cv2.putText') as put:
            draw_c2_prompt(
                frame,
                sentence=sentence,
                message='Speak now',
                enrollment=False,
            )
        overlay_puts = self._speak_now_overlay_puts(put.call_args_list)
        self.assertEqual(len(overlay_puts), 1)
        call = overlay_puts[0]
        scale = call.args[4]
        self.assertGreaterEqual(scale, 0.5)
        (tw, th), baseline = cv2.getTextSize(
            'Speak now', cv2.FONT_HERSHEY_SIMPLEX, scale, call.args[6],
        )
        pos = call.args[2]
        self.assertAlmostEqual(pos[0] + tw / 2, 640 / 2, delta=2)
        panel_msgs = [
            c for c in put.call_args_list
            if c.args[1] == 'Speak now' and c.args[2] == (20, 78)
        ]
        self.assertEqual(panel_msgs, [])
        titles = [c for c in put.call_args_list if c.args[1] == 'CHALLENGE 2']
        self.assertEqual(len(titles), 1)
        panel_lines = [
            c for c in put.call_args_list
            if c.args[2][0] == 20 and c.args[2][1] >= 120
        ]
        rendered = ' '.join(c.args[1] for c in panel_lines)
        self.assertEqual(rendered, sentence)

    def test_authentication_non_ready_status_in_panel(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for message in ('Wait for Speak now.', 'Preparing microphone...', 'Checking voice...'):
            with self.subTest(message=message):
                frame = np.zeros((480, 640, 3), np.uint8)
                with patch('cv2.putText') as put:
                    draw_c2_prompt(
                        frame,
                        sentence='One two three.',
                        message=message,
                        enrollment=False,
                    )
                overlay = self._speak_now_overlay_puts(put.call_args_list)
                self.assertEqual(overlay, [])
                panel = [c for c in put.call_args_list if c.args[1] == message]
                self.assertEqual(len(panel), 1)
                self.assertEqual(panel[0].args[2], (20, 78))
                titles = [c for c in put.call_args_list if c.args[1] == 'CHALLENGE 2']
                self.assertEqual(len(titles), 1)


if __name__ == '__main__':
    unittest.main()
