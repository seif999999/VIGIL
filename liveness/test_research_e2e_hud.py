"""Tests for research E2E simple HUD (no GUI)."""

from __future__ import annotations

import unittest

from research_e2e_decision import E2EPhase
from research_e2e_hud import (
    HUD_ENROLL_TOTAL_S,
    build_hud_time_bar,
    build_simple_hud_model,
    hud_mode_display_label,
    plain_language_reason,
)
from research_e2e_pad import FROZEN_PAD_WINDOW_S


class ModeLabelTests(unittest.TestCase):
    def test_challenge_is_active(self) -> None:
        self.assertEqual(hud_mode_display_label("challenge"), "ACTIVE")

    def test_active_alias_is_active(self) -> None:
        self.assertEqual(hud_mode_display_label("active"), "ACTIVE")

    def test_passive(self) -> None:
        self.assertEqual(hud_mode_display_label("passive"), "PASSIVE")

    def test_model_never_says_challenge(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="starting",
            auth_mode="challenge",
            pad_elapsed_s=0.0,
            pad_remain_s=5.0,
            live_fasnet_real=None,
            live_distance=None,
            live_recognized=None,
            identity_name=None,
            face_decision="FACE_OK",
            face_count=1,
            pad_state="—",
        )
        self.assertEqual(m.mode_label, "ACTIVE")
        self.assertNotIn("challenge", m.mode_label.lower())


class PlainReasonTests(unittest.TestCase):
    def test_pad_spoof(self) -> None:
        self.assertEqual(
            plain_language_reason(
                reason="pad_spoof", phase=E2EPhase.COLLECTING_PAD, pad_state="SPOOF"
            ),
            "Not a live face",
        )

    def test_unknown_identity(self) -> None:
        self.assertEqual(
            plain_language_reason(
                reason="unknown_identity", phase=E2EPhase.DENY
            ),
            "Face not recognized",
        )

    def test_accept(self) -> None:
        self.assertEqual(
            plain_language_reason(
                reason="joint_confident_real_and_match", phase=E2EPhase.ACCEPT
            ),
            "Passed",
        )


class HudTimeBarTests(unittest.TestCase):
    def test_pad_window_fraction_and_text(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.COLLECTING_PAD,
            pad_elapsed_s=2.3,
        )
        self.assertAlmostEqual(frac, 2.3 / FROZEN_PAD_WINDOW_S)
        self.assertEqual(text, f"2.3 / {FROZEN_PAD_WINDOW_S:.1f} s")

    def test_post_c1_pad_window(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.COLLECTING_POST_C1_PAD,
            pad_elapsed_s=4.0,
        )
        self.assertAlmostEqual(frac, 0.8)
        self.assertEqual(text, f"4.0 / {FROZEN_PAD_WINDOW_S:.1f} s")

    def test_enrollment_bar(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.COLLECTING_PAD,
            pad_elapsed_s=0.0,
            enroll_count=3,
            enroll_elapsed_s=10.0,
        )
        self.assertAlmostEqual(frac, 10.0 / HUD_ENROLL_TOTAL_S)
        self.assertEqual(text, f"10.0 / {HUD_ENROLL_TOTAL_S:.1f} s")

    def test_final_decision_bar_full(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.ACCEPT,
            pad_elapsed_s=0.0,
        )
        self.assertEqual(frac, 1.0)
        self.assertEqual(text, f"{FROZEN_PAD_WINDOW_S:.1f} / {FROZEN_PAD_WINDOW_S:.1f} s")

    def test_deny_bar_full(self) -> None:
        frac, _ = build_hud_time_bar(phase=E2EPhase.DENY, pad_elapsed_s=1.0)
        self.assertEqual(frac, 1.0)

    def test_idle_before_pad_empty(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.CHALLENGE1_RUNNING,
            pad_elapsed_s=99.0,
        )
        self.assertEqual(frac, 0.0)
        self.assertEqual(text, f"0.0 / {FROZEN_PAD_WINDOW_S:.1f} s")


class SimpleHudBuilderTests(unittest.TestCase):
    def test_checking_defaults(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="starting",
            auth_mode="challenge",
            pad_elapsed_s=1.7,
            pad_remain_s=3.2,
            live_fasnet_real=0.91,
            live_distance=10.5,
            live_recognized=False,
            identity_name=None,
            face_decision="FACE_OK",
            face_count=1,
            pad_state="—",
        )
        self.assertEqual(m.status_word, "CHECKING")
        self.assertEqual(m.live_score, "0.91")
        self.assertIn("10.5", m.identity_line)
        self.assertEqual(m.time_to_decision_s, "3")
        self.assertAlmostEqual(m.bar_frac, 1.7 / FROZEN_PAD_WINDOW_S)
        self.assertEqual(m.bar_text, f"1.7 / {FROZEN_PAD_WINDOW_S:.1f} s")

    def test_enrolling(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="",
            auth_mode="passive",
            pad_elapsed_s=0.0,
            pad_remain_s=0.0,
            live_fasnet_real=None,
            live_distance=None,
            live_recognized=None,
            identity_name=None,
            face_decision="FACE_OK",
            face_count=1,
            pad_state="—",
            enroll_count=4,
            enroll_target=15,
            enroll_elapsed_s=22.5,
        )
        self.assertEqual(m.status_word, "ENROLLING 4/15")
        self.assertEqual(m.mode_label, "PASSIVE")
        self.assertAlmostEqual(m.bar_frac, 22.5 / HUD_ENROLL_TOTAL_S)
        self.assertEqual(m.bar_text, f"22.5 / {HUD_ENROLL_TOTAL_S:.1f} s")


if __name__ == "__main__":
    unittest.main()
