"""Unit tests for S3 B3 vs S3+ voice rule-set decision helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from research_rule_sets import (
    REASON_B3_TRANSCRIPT_MISMATCH,
    REASON_LATE_RESPONSE_ONSET,
    RTCAPTCHA_SPEECH_ONSET_MAX_S,
    VERDICT_ACCEPT,
    VERDICT_DENY,
    C2EvidenceSnapshot,
    dual_verdict_from_snapshot,
    speech_onset_late,
    verdict_b3_from_snapshot,
    verdict_plus_from_snapshot,
    snapshot_from_c2,
)


def _ok_snap(**kwargs) -> C2EvidenceSnapshot:
    base = dict(
        has_audio=True,
        response_start_t=1.0,
        response_end_t=3.0,
        response_open_t=0.5,
        issued_t=0.2,
        speech_ms=2000,
        ended_by_silence=True,
        audio_ok=True,
        word_errors=0,
        speaker_ok=True,
        lipsync_ok=True,
        face_frames=6,
        face_coverage_ok=True,
    )
    base.update(kwargs)
    return C2EvidenceSnapshot(**base)


class C2RuleSetVoiceTests(unittest.TestCase):
    def test_one_word_error_b3_rejects_plus_accepts(self) -> None:
        snap = _ok_snap(word_errors=1)
        b3, _ = verdict_b3_from_snapshot(snap)
        pl, _ = verdict_plus_from_snapshot(snap)
        self.assertEqual(b3, VERDICT_DENY)
        self.assertEqual(pl, VERDICT_ACCEPT)

    def test_three_word_errors_both_reject(self) -> None:
        snap = _ok_snap(word_errors=3)
        dv = dual_verdict_from_snapshot(snap)
        self.assertEqual(dv.verdict_b3, VERDICT_DENY)
        self.assertEqual(dv.verdict_plus, VERDICT_DENY)

    def test_onset_5_5s_both_reject(self) -> None:
        snap = _ok_snap(response_open_t=0.1, response_start_t=5.6)
        self.assertTrue(speech_onset_late(snap))
        dv = dual_verdict_from_snapshot(snap)
        self.assertEqual(dv.verdict_b3_reason, REASON_LATE_RESPONSE_ONSET)
        self.assertEqual(dv.verdict_plus_reason, REASON_LATE_RESPONSE_ONSET)

    def test_onset_4_5s_passes_onset_rule(self) -> None:
        snap = _ok_snap(response_open_t=0.1, response_start_t=4.6)
        self.assertLessEqual(4.6 - 0.1, RTCAPTCHA_SPEECH_ONSET_MAX_S)
        self.assertFalse(speech_onset_late(snap))
        b3, b3r = verdict_b3_from_snapshot(snap)
        pl, plr = verdict_plus_from_snapshot(snap)
        self.assertNotEqual(b3r, REASON_LATE_RESPONSE_ONSET)
        self.assertNotEqual(plr, REASON_LATE_RESPONSE_ONSET)
        self.assertEqual(b3, VERDICT_ACCEPT)
        self.assertEqual(pl, VERDICT_ACCEPT)

    def test_pad_veto_b3_and_plus_reject_t009(self) -> None:
        snap = _ok_snap(pad_spoof_veto=True)
        self.assertEqual(verdict_plus_from_snapshot(snap)[0], VERDICT_DENY)
        self.assertEqual(verdict_b3_from_snapshot(snap)[0], VERDICT_DENY)
        self.assertEqual(verdict_b3_from_snapshot(snap)[1], "pad_spoof")

    def test_face_gap_plus_rejects_b3_accepts(self) -> None:
        snap = _ok_snap(max_face_gap_s=1.5)
        self.assertEqual(verdict_plus_from_snapshot(snap)[1], "face_lost")
        self.assertEqual(verdict_b3_from_snapshot(snap)[0], VERDICT_ACCEPT)

    def test_zero_face_both_reject(self) -> None:
        snap = _ok_snap(per_frame_face_fail="face_lost", capture_fail_reason="face_lost")
        dv = dual_verdict_from_snapshot(snap)
        self.assertEqual(dv.verdict_b3, VERDICT_DENY)
        self.assertEqual(dv.verdict_plus, VERDICT_DENY)

    def test_disable_t019_restores_exact_words(self) -> None:
        from research_thesis_rules import RULE_T019, plus_max_word_errors

        self.assertEqual(plus_max_word_errors(frozenset()), 2)
        self.assertEqual(plus_max_word_errors(frozenset({RULE_T019})), 0)

    def test_b3_transcript_reason(self) -> None:
        snap = _ok_snap(word_errors=1)
        self.assertEqual(verdict_b3_from_snapshot(snap)[1], REASON_B3_TRANSCRIPT_MISMATCH)

    def test_shadow_returns_both_after_plus_only_fail(self) -> None:
        snap = _ok_snap(
            plus_first_fail_reason="face_lost",
            max_face_gap_s=1.5,
            pad_spoof_veto=False,
        )
        dv = dual_verdict_from_snapshot(snap)
        self.assertEqual(dv.plus_first_fail_reason, "face_lost")
        self.assertEqual(dv.verdict_plus, VERDICT_DENY)
        self.assertEqual(dv.verdict_b3, VERDICT_ACCEPT)


class SnapshotFromC2Tests(unittest.TestCase):
    def test_numpy_audio_does_not_break_has_audio(self) -> None:
        capture = SimpleNamespace(
            faces=[],
            audio=np.zeros(1600, np.float32),
            audio_t=np.arange(1600, dtype=np.float64) / 16000,
            fail_reason="",
            issued_t=0.0,
            response_open_t=0.5,
            response_start_t=1.0,
            response_end_t=2.0,
            speech_ms=1000,
            ended_by_silence=True,
            per_frame_face_fail="",
            plus_first_fail_reason="",
        )
        result = SimpleNamespace(
            fail_reason="",
            word_errors=0,
            speaker_ok=True,
            lipsync_ok=True,
        )
        snap = snapshot_from_c2(capture, result)
        self.assertTrue(snap.has_audio)


if __name__ == "__main__":
    unittest.main()