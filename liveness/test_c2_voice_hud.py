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


if __name__ == '__main__':
    unittest.main()
