"""Operating point tests: auth PAD 0.99, identity UNCERTAIN zone 7.0-9.0,
joint routing table, passive reasons, post-C1 same-identity gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from functools import partial

import live_enrollment
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from attempt_logger import classify_deny_kind
from fasnet_liveness import FasNetClass, FasNetResult
from live_enrollment import (
    ENROLL_PHRASE_CENTER,
    ENROLL_PHRASE_TURN_LEFT,
    ENROLL_PHRASE_TURN_RIGHT,
    LIVE_ENROLL_TARGET_COUNT,
    enroll_success_line,
    frame_pad_state_real,
    run_live_enroll_loop,
)
from research_e2e_decision import (
    IDENTITY_CONFIDENT_MATCH_L2,
    IDENTITY_AGG_MEDIAN,
    REASON_IDENTITY_CHANGED_AFTER_C1,
    REASON_POST_C1_FUSION_ACCEPT,
    REASON_POST_C1_FUSION_ACCEPT_ID_UNCERTAIN,
    REASON_POST_C1_REAL_ID_UNCERTAIN,
    REASON_PASSIVE_IDENTITY_UNCERTAIN,
    REASON_PASSIVE_JOINT_UNCERTAIN,
    REASON_PASSIVE_PAD_UNCERTAIN,
    E2EDecision,
    E2EPhase,
    IdentityState,
    apply_passive_mode_route,
    enforce_same_identity_after_c1,
    frozen_pad_banner,
    route_after_pad_window,
    summarize_identity,
)
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_REAL_MIN,
    FrozenPadWindowBuffer,
    eval_from_observation,
)
from test_live_enrollment import _PhaseDetector, _real_fas


def _eval(real: float) -> dict:
    return eval_from_observation(
        face_decision="FACE_OK",
        fasnet_native_class="REAL",
        fasnet_real_score_avg=real,
        fasnet_spoof_score_combined=max(0.0, 1.0 - real),
        fasnet_error=None,
    )


def _window_state(real: float) -> str:
    buf = FrozenPadWindowBuffer()
    d = None
    for i in range(5):
        d = buf.add(perf_t=100.0 + i * 0.9, eval_row=_eval(real))
        assert d is None
    d = buf.add(perf_t=105.0, eval_row=_eval(real))
    assert d is not None
    return d.state


def _idn(d: float, name: str = "Seif"):
    return summarize_identity([(d, name)])


class AuthPadThresholdTests(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(AUTH_PAD_REAL_MIN, 0.99)
        self.assertEqual(FROZEN_PAD_REAL_MIN, 0.95)
        self.assertEqual(FrozenPadWindowBuffer().real_min, 0.99)
        self.assertEqual(frozen_pad_banner()["real_min"], 0.99)

    def test_window_median_0985_uncertain_0995_real(self) -> None:
        self.assertEqual(_window_state(0.985), "UNCERTAIN")
        self.assertEqual(_window_state(0.995), "REAL")

    def test_enrollment_frame_check_stays_095(self) -> None:
        ok, _ = frame_pad_state_real(
            face_decision="FACE_OK", fas=_real_fas(0.96)
        )
        self.assertTrue(ok)
        ok, _ = frame_pad_state_real(
            face_decision="FACE_OK", fas=_real_fas(0.94)
        )
        self.assertFalse(ok)


class IdentityZoneTests(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(IDENTITY_CONFIDENT_MATCH_L2, 7.0)
        self.assertEqual(_idn(6.9).state, IdentityState.MATCH)
        self.assertEqual(_idn(7.0).state, IdentityState.UNCERTAIN)
        self.assertEqual(_idn(8.9).state, IdentityState.UNCERTAIN)
        self.assertEqual(_idn(9.0).state, IdentityState.UNKNOWN)

    def test_recognized_semantics_d_lt_9(self) -> None:
        self.assertTrue(_idn(5.9).recognized)
        self.assertTrue(_idn(8.9).recognized)
        self.assertFalse(_idn(9.0).recognized)

    def test_median_policy_uses_decision_distance(self) -> None:
        idn = summarize_identity(
            [(5.0, "A"), (7.0, "A"), (7.5, "A")], agg_policy=IDENTITY_AGG_MEDIAN
        )
        self.assertEqual(idn.state, IdentityState.UNCERTAIN)
        self.assertEqual(idn.decision_distance, 7.0)


class RoutingTableTests(unittest.TestCase):
    def _r(self, pad: str, d: float, post: bool = False):
        return route_after_pad_window(
            pad_state=pad, identity=_idn(d), post_challenge1=post
        )

    def test_pre_c1_rows(self) -> None:
        r = self._r("REAL", 5.0)
        self.assertEqual(
            (r.decision, r.reason),
            (E2EDecision.ACCEPT, "joint_confident_real_and_match"),
        )
        r = self._r("REAL", 7.0)
        self.assertEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)
        self.assertEqual(r.phase, E2EPhase.AWAITING_CHALLENGE1)
        self.assertEqual(r.reason, "joint_uncertain_pad_real_identity_uncertain")
        r = self._r("UNCERTAIN", 5.0)
        self.assertEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)
        self.assertEqual(r.reason, "joint_uncertain_pad_uncertain_identity_match")
        r = self._r("UNCERTAIN", 7.0)
        self.assertEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)
        self.assertEqual(
            r.reason, "joint_uncertain_pad_uncertain_identity_uncertain"
        )

    def test_post_c1_rows(self) -> None:
        r = self._r("REAL", 5.0, True)
        self.assertEqual(
            (r.decision, r.reason),
            (E2EDecision.ACCEPT, "post_c1_pad_real_and_match"),
        )
        r = self._r("UNCERTAIN", 5.0, True)
        self.assertEqual(
            (r.decision, r.reason),
            (E2EDecision.ACCEPT, REASON_POST_C1_FUSION_ACCEPT),
        )
        r = self._r("REAL", 7.0, True)
        self.assertEqual(
            (r.decision, r.reason),
            (E2EDecision.ACCEPT, "post_c1_fusion_gesture_ok_real_identity_uncertain"),
        )
        self.assertEqual(r.reason, REASON_POST_C1_REAL_ID_UNCERTAIN)
        r = self._r("UNCERTAIN", 7.0, True)
        self.assertEqual(
            (r.decision, r.reason),
            (
                E2EDecision.ACCEPT,
                "post_c1_fusion_gesture_ok_not_spoof_identity_uncertain",
            ),
        )
        self.assertEqual(r.reason, REASON_POST_C1_FUSION_ACCEPT_ID_UNCERTAIN)

    def test_unchanged_branches_with_new_state(self) -> None:
        for post in (False, True):
            self.assertEqual(self._r("SPOOF", 7.0, post).reason, "pad_spoof")
            self.assertEqual(
                self._r("REAL", 9.5, post).reason, "unknown_identity"
            )
            self.assertEqual(
                self._r("UNCERTAIN", 9.5, post).reason, "unknown_identity"
            )
        r = route_after_pad_window(
            pad_state="REAL", identity=summarize_identity([]), post_challenge1=True
        )
        self.assertEqual(r.reason, "identity_unavailable")
        r = route_after_pad_window(
            pad_state="INVALID", identity=_idn(7.0), invalid_retry_count=0
        )
        self.assertEqual(r.decision, E2EDecision.RETRY)


class PassiveReasonTests(unittest.TestCase):
    def _p(self, pad: str, d: float):
        raw = route_after_pad_window(pad_state=pad, identity=_idn(d))
        self.assertEqual(raw.decision, E2EDecision.CHALLENGE1_REQUIRED)
        return apply_passive_mode_route(raw)

    def test_three_reasons(self) -> None:
        r = self._p("UNCERTAIN", 5.0)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "passive_pad_uncertain")
        self.assertEqual(r.reason, REASON_PASSIVE_PAD_UNCERTAIN)
        r = self._p("REAL", 7.0)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "passive_identity_uncertain")
        self.assertEqual(r.reason, REASON_PASSIVE_IDENTITY_UNCERTAIN)
        r = self._p("UNCERTAIN", 7.0)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "passive_joint_uncertain")
        self.assertEqual(r.reason, REASON_PASSIVE_JOINT_UNCERTAIN)

    def test_logged_as_uncertain_deny_kind(self) -> None:
        for reason in (
            "passive_pad_uncertain",
            "passive_identity_uncertain",
            "passive_joint_uncertain",
        ):
            self.assertEqual(classify_deny_kind("DENY", reason), "uncertain")

    def test_real_match_still_accepts_in_passive(self) -> None:
        raw = route_after_pad_window(pad_state="REAL", identity=_idn(5.0))
        self.assertEqual(apply_passive_mode_route(raw).decision, E2EDecision.ACCEPT)


class SameIdentityAfterC1Tests(unittest.TestCase):
    def test_new_accept_reasons_downgraded_on_identity_change(self) -> None:
        for pad, d in (("REAL", 7.0), ("UNCERTAIN", 7.0), ("REAL", 5.0)):
            idn = _idn(d, "Intruder")
            route = route_after_pad_window(
                pad_state=pad, identity=idn, post_challenge1=True
            )
            self.assertEqual(route.decision, E2EDecision.ACCEPT)
            out = enforce_same_identity_after_c1(
                route, identity=idn, expected_identity="Seif", post_challenge1=True
            )
            self.assertEqual(out.decision, E2EDecision.DENY, (pad, d))
            self.assertEqual(out.reason, REASON_IDENTITY_CHANGED_AFTER_C1)
            # missing expected identity fails closed
            out = enforce_same_identity_after_c1(
                route, identity=idn, expected_identity=None, post_challenge1=True
            )
            self.assertEqual(out.decision, E2EDecision.DENY)

    def test_new_accept_reasons_pass_for_same_identity(self) -> None:
        idn = _idn(7.0, "Seif")
        route = route_after_pad_window(
            pad_state="REAL", identity=idn, post_challenge1=True
        )
        out = enforce_same_identity_after_c1(
            route, identity=idn, expected_identity="Seif", post_challenge1=True
        )
        self.assertEqual(out.decision, E2EDecision.ACCEPT)


class EnrollTurnPhasesFlagTests(unittest.TestCase):
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_turn_phases_false_saves_after_frontal(
        self, mock_embed: MagicMock
    ) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        pd = _PhaseDetector(LIVE_ENROLL_TARGET_COUNT, stay_frontal=True)
        t = [0.0]

        def _embed(frame_in, lm, onnx_fwd=None, **kwargs):
            pd.n += 1
            t[0] += 0.5
            e = np.random.randn(128).astype(np.float64)
            return (e / np.linalg.norm(e) * 8.0).tolist(), None, 1.0, None

        mock_embed.side_effect = _embed
        spoken: list[str] = []
        cap = MagicMock()
        cap.read.return_value = (True, frame)
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()

        def speak(text: str, *, blocking: bool = False) -> None:
            spoken.append(text)

        def clock() -> float:
            t[0] += 0.05
            return t[0]

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(live_enrollment, "append_enrollment_log",
                         side_effect=partial(live_enrollment.append_enrollment_log,
                                             path=Path(td) / "live_enroll_log.jsonl")),
        ):
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=pd,
                fasnet=fasnet,
                facenet=MagicMock(),
                identity="user_1",
                live_path=live_path,
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: False,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=clock,
                turn_phases=False,
            )
            self.assertTrue(ok, msg)
            self.assertEqual(msg, "saved")
            db = json.loads(live_path.read_text(encoding="utf-8"))
        rec = db["identities"]["user_1"]
        self.assertEqual(len(rec["embeddings"]), LIVE_ENROLL_TARGET_COUNT)
        self.assertNotIn("turned_embeddings", rec)
        self.assertNotIn(ENROLL_PHRASE_TURN_LEFT, spoken)
        self.assertNotIn(ENROLL_PHRASE_TURN_RIGHT, spoken)
        self.assertNotIn(ENROLL_PHRASE_CENTER, spoken)
        self.assertIn(enroll_success_line("user_1"), spoken)


if __name__ == "__main__":
    unittest.main()
