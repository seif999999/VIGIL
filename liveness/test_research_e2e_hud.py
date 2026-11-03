"""Tests for research E2E simple HUD (no GUI)."""

from __future__ import annotations

import unittest

from research_e2e_decision import E2EPhase
from research_e2e_hud import (
    build_simple_hud_model,
    plain_language_reason,
)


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


class SimpleHudBuilderTests(unittest.TestCase):
    def test_checking_defaults(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="starting",
            auth_mode="challenge",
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

    def test_enrolling(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="",
            auth_mode="challenge",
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
        )
        self.assertEqual(m.status_word, "ENROLLING 4/15")


if __name__ == "__main__":
    unittest.main()
