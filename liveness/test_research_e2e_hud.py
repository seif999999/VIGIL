"""Tests for research E2E simple HUD (no GUI)."""

from __future__ import annotations

import unittest

from research_e2e_decision import E2EPhase, IdentityState
from research_e2e_hud import (
    HUD_ENROLL_TOTAL_S,
    build_hud_time_bar,
    HUD_EMPTY_GALLERY_HINT,
    build_simple_hud_model,
    hud_known_person_label,
    hud_mode_display_label,
    hud_real_person_label,
    plain_language_reason,
)
from research_e2e_pad import FROZEN_PAD_WINDOW_S


class ModeLabelTests(unittest.TestCase):
    def test_challenge_is_active(self) -> None:
        self.assertEqual(hud_mode_display_label("challenge"), "ACTIVE")

    def test_fixed_and_random_labels(self) -> None:
        self.assertEqual(hud_mode_display_label("fixed"), "FIXED C1")
        self.assertEqual(hud_mode_display_label("random"), "RANDOM C1")


class RealKnownLabelTests(unittest.TestCase):
    def test_real_person_matrix(self) -> None:
        cases = [
            ("REAL", "FACE_OK", 1, "YES"),
            ("SPOOF", "FACE_OK", 1, "NO"),
            ("UNCERTAIN", "FACE_OK", 1, "UNSURE"),
            ("INVALID", "FACE_OK", 1, "-"),
            ("REAL", "NO_FACE", 0, "-"),
            ("SPOOF", "NO_FACE", 0, "-"),
        ]
        for pad, fd, fc, want in cases:
            self.assertEqual(
                hud_real_person_label(pad_state=pad, face_decision=fd, face_count=fc),
                want,
                (pad, fd, fc),
            )

    def test_known_person_matrix(self) -> None:
        self.assertEqual(
            hud_known_person_label(identity_state="MATCH", matched_name="Seif"),
            "Seif",
        )
        self.assertEqual(
            hud_known_person_label(identity_state="UNKNOWN", matched_name=None),
            "UNKNOWN",
        )
        self.assertEqual(
            hud_known_person_label(identity_state="UNAVAILABLE", matched_name=None),
            "-",
        )
        self.assertEqual(
            hud_known_person_label(identity_state=None, matched_name=None),
            "-",
        )

    def test_stranger_reason_line(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="unknown_identity",
            auth_mode="challenge",
            pad_elapsed_s=1.0,
            pad_remain_s=4.0,
            live_fasnet_real=0.97,
            live_distance=10.0,
            live_recognized=False,
            identity_state=IdentityState.UNKNOWN.value,
            matched_name=None,
            live_matched_name=None,
            face_decision="FACE_OK",
            face_count=1,
            pad_state="REAL",
        )
        self.assertEqual(m.real_person, "YES")
        self.assertEqual(m.known_person, "UNKNOWN")
        self.assertEqual(m.reason_line, "Real person, not recognized")

    def test_spoof_reason_overrides_stranger(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="pad_spoof",
            auth_mode="challenge",
            pad_elapsed_s=1.0,
            pad_remain_s=4.0,
            live_fasnet_real=0.1,
            live_distance=5.0,
            live_recognized=True,
            identity_state=IdentityState.MATCH.value,
            matched_name="Seif",
            live_matched_name="Seif",
            face_decision="FACE_OK",
            face_count=1,
            pad_state="SPOOF",
        )
        self.assertEqual(m.real_person, "NO")
        self.assertEqual(m.reason_line, "Not a live face")

    def test_live_match_shows_name(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="starting",
            auth_mode="challenge",
            pad_elapsed_s=0.5,
            pad_remain_s=4.5,
            live_fasnet_real=0.96,
            live_distance=3.2,
            live_recognized=True,
            identity_state=None,
            matched_name=None,
            live_matched_name="Seif",
            face_decision="FACE_OK",
            face_count=1,
            pad_state="REAL",
        )
        self.assertEqual(m.known_person, "Seif")
        self.assertEqual(m.identity_distance, "3.2")

    def test_all_real_known_display_pairs(self) -> None:
        for real in ("YES", "NO", "UNSURE", "-"):
            for known in ("Seif", "UNKNOWN", "-"):
                pad = {
                    "YES": "REAL",
                    "NO": "SPOOF",
                    "UNSURE": "UNCERTAIN",
                    "-": "INVALID",
                }[real]
                fc = 0 if real == "-" and known == "-" else 1
                fd = "NO_FACE" if fc == 0 else "FACE_OK"
                id_st = (
                    "MATCH"
                    if known == "Seif"
                    else ("UNKNOWN" if known == "UNKNOWN" else None)
                )
                m = build_simple_hud_model(
                    phase=E2EPhase.COLLECTING_PAD,
                    last_reason="starting",
                    auth_mode="challenge",
                    pad_elapsed_s=0.0,
                    pad_remain_s=5.0,
                    live_fasnet_real=None,
                    live_distance=None,
                    live_recognized=None,
                    identity_state=id_st,
                    matched_name="Seif" if known == "Seif" else None,
                    live_matched_name=None,
                    face_decision=fd,
                    face_count=fc,
                    pad_state=pad if fc else "—",
                )
                self.assertEqual(m.real_person, real)
                self.assertEqual(m.known_person, known)


class PlainReasonTests(unittest.TestCase):
    def test_pad_spoof(self) -> None:
        self.assertEqual(
            plain_language_reason(
                reason="pad_spoof", phase=E2EPhase.COLLECTING_PAD, pad_state="SPOOF"
            ),
            "Not a live face",
        )


class HudTimeBarTests(unittest.TestCase):
    def test_pad_window_fraction_and_text(self) -> None:
        frac, text = build_hud_time_bar(
            phase=E2EPhase.COLLECTING_PAD,
            pad_elapsed_s=2.3,
        )
        self.assertAlmostEqual(frac, 2.3 / FROZEN_PAD_WINDOW_S)
        self.assertEqual(text, f"2.3 / {FROZEN_PAD_WINDOW_S:.1f} s")


class SimpleHudBuilderTests(unittest.TestCase):
    def test_empty_gallery_hint(self) -> None:
        m = build_simple_hud_model(
            phase=E2EPhase.COLLECTING_PAD,
            last_reason="starting",
            auth_mode="challenge",
            pad_elapsed_s=0.0,
            pad_remain_s=5.0,
            live_fasnet_real=None,
            live_distance=None,
            live_recognized=None,
            identity_state=None,
            matched_name=None,
            live_matched_name=None,
            face_decision="NO_FACE",
            face_count=0,
            pad_state="—",
            gallery_empty=True,
        )
        self.assertEqual(m.reason_line, HUD_EMPTY_GALLERY_HINT)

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
            identity_state=None,
            matched_name=None,
            live_matched_name=None,
            face_decision="FACE_OK",
            face_count=1,
            pad_state="—",
            enroll_count=4,
            enroll_target=15,
            enroll_elapsed_s=22.5,
        )
        self.assertEqual(m.status_word, "ENROLLING 4/15")


if __name__ == "__main__":
    unittest.main()
