"""Research E2E decision + PAD buffer + API smoke tests (no camera)."""

from __future__ import annotations

import inspect
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from challenge1_session import Challenge1FailReason
from facenet_identity import MATCH_THRESHOLD, MATCH_THRESHOLD_STATUS
from live_runtime import InterruptFlag
from research_e2e_decision import (
    FACENET_UNCERTAIN_GAP,
    IDENTITY_AGG_MEDIAN,
    IDENTITY_CONFIDENT_MATCH_L2,
    IDENTITY_AGG_MIN,
    REASON_PASSIVE_PAD_UNCERTAIN,
    STAGE_STATUS,
    E2EDecision,
    E2EPhase,
    IdentityState,
    apply_always_challenge1_route,
    apply_passive_mode_route,
    compare_agg_decisions,
    route_after_challenge1,
    route_after_pad_window,
    summarize_identity,
)
from challenge1_pose import HeadDirection
from challenge1_session import Challenge1Config, Challenge1Phase, Challenge1Session
from research_e2e_challenge1 import (
    RESEARCH_C1_DIRECTIONS,
    RESEARCH_C1_N_STEPS,
    RESEARCH_C1_STEP_TIMEOUT_MS,
    ResearchChallenge1Timing,
    research_challenge1_config,
    sample_single_instruction,
)
from research_e2e_pad import (
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_MIN_VALID,
    FROZEN_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    FROZEN_PAD_WINDOW_S,
    FrozenPadWindowBuffer,
    eval_from_observation,
)


def _usable_eval(real: float, spoof: float | None = None, t: datetime | None = None) -> dict:
    ts = (t or datetime.now(timezone.utc)).isoformat()
    spoof_c = spoof if spoof is not None else max(0.0, 1.0 - real)
    return eval_from_observation(
        face_decision="FACE_OK",
        fasnet_native_class="REAL" if real >= 0.5 else "SPOOF",
        fasnet_real_score_avg=real,
        fasnet_spoof_score_combined=spoof_c,
        fasnet_error=None,
        timestamp_utc=ts,
    )


class FrozenPadConstantsTests(unittest.TestCase):
    def test_frozen_values(self) -> None:
        self.assertEqual(FROZEN_PAD_WINDOW_S, 5.0)
        self.assertEqual(FROZEN_PAD_REAL_MIN, 0.95)
        self.assertEqual(FROZEN_PAD_SPOOF_MIN, 0.85)
        self.assertEqual(FROZEN_PAD_MIN_VALID, 5)
        self.assertEqual(MATCH_THRESHOLD, 9.0)
        self.assertEqual(STAGE_STATUS["challenge2_voice"], "IMPLEMENTED_OPERATING_POINT_NOT_CALIBRATED")
        self.assertEqual(AUTH_PAD_REAL_MIN, 0.99)
        self.assertEqual(
            STAGE_STATUS["facenet_uncertain_zone"],
            "OPERATING_POINT_7.0_9.0_NOT_CALIBRATED",
        )
        self.assertEqual(STAGE_STATUS["challenge1_on_real_match"], "DISABLED_BY_THESIS")
        self.assertIn("NOT calibrated", FACENET_UNCERTAIN_GAP)
        self.assertIn("OPERATING POINT", FACENET_UNCERTAIN_GAP)
        self.assertIn("UNVALIDATED_FRIEND_THRESHOLD", FACENET_UNCERTAIN_GAP)


class PadBufferTests(unittest.TestCase):
    def test_non_overlapping_window_emits_after_5s(self) -> None:
        buf = FrozenPadWindowBuffer()
        t0 = 100.0
        decision = None
        for i in range(5):
            decision = buf.add(perf_t=t0 + i * 0.9, eval_row=_usable_eval(0.99))
            self.assertIsNone(decision)
        decision = buf.add(perf_t=t0 + 5.0, eval_row=_usable_eval(0.99))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.state, "REAL")
        self.assertGreaterEqual(decision.n_valid, 5)
        self.assertEqual(buf.n_frames(), 0)

    def test_insufficient_valid_is_invalid(self) -> None:
        buf = FrozenPadWindowBuffer()
        t0 = 0.0
        for i in range(3):
            buf.add(
                perf_t=t0 + i,
                eval_row=eval_from_observation(
                    face_decision="NO_FACE",
                    fasnet_native_class=None,
                    fasnet_real_score_avg=None,
                    fasnet_spoof_score_combined=None,
                    fasnet_error=None,
                ),
            )
        d = buf.add(perf_t=t0 + 5.0, eval_row=_usable_eval(0.99))
        self.assertIsNotNone(d)
        assert d is not None
        self.assertIn(d.state, ("INVALID", "ERROR"))
        self.assertNotEqual(d.state, "REAL")


class DecisionRoutingTests(unittest.TestCase):
    def test_spoof_denies(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        r = route_after_pad_window(pad_state="SPOOF", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "pad_spoof")

    def test_unknown_identity_denies_even_if_real(self) -> None:
        idn = summarize_identity([(12.0, "Seif")])
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertFalse(idn.recognized)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "unknown_identity")
        # Must not mislabel UNKNOWN as UNCERTAIN
        self.assertNotEqual(idn.state, IdentityState.UNCERTAIN_NOT_AVAILABLE)

    def test_real_match_accepts_directly_no_challenge1(self) -> None:
        idn = summarize_identity([(4.0, "Seif")])
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.ACCEPT)
        self.assertEqual(r.phase, E2EPhase.ACCEPT)
        self.assertEqual(r.reason, "joint_confident_real_and_match")
        self.assertNotEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)

    def test_uncertain_match_requires_c1(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        r = route_after_pad_window(pad_state="UNCERTAIN", identity=idn)
        self.assertEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)
        self.assertEqual(r.phase, E2EPhase.AWAITING_CHALLENGE1)
        self.assertIn("uncertain", r.reason)

    def test_post_c1_real_match_accepts(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        r = route_after_pad_window(
            pad_state="REAL", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.ACCEPT)
        self.assertEqual(r.phase, E2EPhase.ACCEPT)

    def test_post_c1_uncertain_match_fusion_accepts(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        r = route_after_pad_window(
            pad_state="UNCERTAIN", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.ACCEPT)
        self.assertEqual(r.phase, E2EPhase.ACCEPT)
        self.assertEqual(r.reason, "post_c1_fusion_gesture_ok_not_spoof_match")
        self.assertEqual(r.next_action, "accept_face_stage_research_only")

    def test_invalid_retries_then_deny(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        r0 = route_after_pad_window(
            pad_state="INVALID", identity=idn, invalid_retry_count=0
        )
        self.assertEqual(r0.decision, E2EDecision.RETRY)
        r1 = route_after_pad_window(
            pad_state="INVALID", identity=idn, invalid_retry_count=2
        )
        self.assertEqual(r1.decision, E2EDecision.DENY)

    def test_identity_unavailable_denies(self) -> None:
        idn = summarize_identity([])
        self.assertEqual(idn.state, IdentityState.UNAVAILABLE)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "identity_unavailable")

    def test_frozen_routing_unchanged_after_passive_wrapper_import(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        raw = route_after_pad_window(pad_state="UNCERTAIN", identity=idn)
        self.assertEqual(raw.decision, E2EDecision.CHALLENGE1_REQUIRED)

    def test_always_c1_upgrades_confident_real_match(self) -> None:
        idn = summarize_identity([(4.0, "Seif")])
        raw = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(raw.decision, E2EDecision.ACCEPT)
        routed = apply_always_challenge1_route(raw, post_challenge1=False)
        self.assertEqual(routed.decision, E2EDecision.CHALLENGE1_REQUIRED)
        self.assertEqual(routed.phase, E2EPhase.AWAITING_CHALLENGE1)
        self.assertEqual(routed.reason, "always_c1_joint_confident_real_and_match")

    def test_always_c1_skips_post_c1_accept_upgrade(self) -> None:
        idn = summarize_identity([(4.0, "Seif")])
        raw = route_after_pad_window(
            pad_state="REAL", identity=idn, post_challenge1=True
        )
        self.assertEqual(raw.decision, E2EDecision.ACCEPT)
        self.assertEqual(
            apply_always_challenge1_route(raw, post_challenge1=True),
            raw,
        )

    def test_challenge1_gesture_gates_post_pad_never_accept(self) -> None:
        ok = route_after_challenge1(succeeded_gesture=True, fail_reason="NONE")
        # Recenter first — immediate COLLECTING while still yawed breaks DeepFace.
        self.assertEqual(ok.phase, E2EPhase.RECENTERING_POST_C1)
        self.assertNotEqual(ok.decision, E2EDecision.ACCEPT)
        self.assertNotEqual(ok.phase, E2EPhase.ACCEPT)
        bad = route_after_challenge1(succeeded_gesture=False, fail_reason="TIMEOUT")
        self.assertEqual(bad.decision, E2EDecision.DENY)

    def test_identity_threshold_rule_unchanged(self) -> None:
        # MATCH_THRESHOLD 9.0 unchanged: just under is no longer MATCH but is
        # still "recognized" (UNCERTAIN zone 6.0-9.0); 9.0 is UNKNOWN.
        under = summarize_identity([(8.999, "A")])
        over = summarize_identity([(9.0, "A")])
        self.assertEqual(under.state, IdentityState.UNCERTAIN)
        self.assertTrue(under.recognized)
        self.assertEqual(over.state, IdentityState.UNKNOWN)
        self.assertFalse(over.recognized)

    def test_identity_uncertain_cases_not_silently_invented(self) -> None:
        """Identity UNCERTAIN is an operating point, labelled not calibrated."""
        idn = summarize_identity([(8.5, "A")])
        self.assertEqual(idn.state, IdentityState.UNCERTAIN)
        self.assertEqual(IDENTITY_CONFIDENT_MATCH_L2, 7.0)
        self.assertEqual(
            STAGE_STATUS["facenet_uncertain_zone"],
            "OPERATING_POINT_7.0_9.0_NOT_CALIBRATED",
        )

    def test_window_min_l2_can_match_despite_mostly_unknown_frames(self) -> None:
        """CONFIRMED amplifier: one low L2 frame makes the whole window MATCH."""
        # 9 impostor-like frames + 1 collision at 2.58 (matches physical pattern).
        distances = [(11.0, "Seif")] * 9 + [(2.5849, "Seif")]
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MIN)
        self.assertEqual(idn.state, IdentityState.MATCH)
        self.assertTrue(idn.recognized)
        self.assertAlmostEqual(idn.best_distance or 0.0, 2.5849, places=4)
        self.assertGreaterEqual(idn.median_distance or 0.0, 9.0)
        self.assertTrue(idn.min_median_disagreement)
        self.assertEqual(idn.n_below_threshold, 1)
        # Default min policy still ACCEPT on REAL + that MATCH.
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.ACCEPT)

    def test_median_agg_denies_when_min_would_false_accept(self) -> None:
        """Experimental median policy: same distances → UNKNOWN → DENY."""
        distances = [(11.0, "Seif")] * 9 + [(2.5849, "Seif")]
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertFalse(idn.recognized)
        self.assertAlmostEqual(idn.decision_distance or 0.0, 11.0, places=4)
        self.assertTrue(idn.min_median_disagreement)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "unknown_identity")

    def test_min_vs_median_compare_helper(self) -> None:
        distances = [(11.0, "Seif")] * 9 + [(8.0, "Seif")]
        cmp = compare_agg_decisions(distances)
        self.assertTrue(cmp["decisions_differ"])
        self.assertEqual(cmp["min"]["state"], "UNCERTAIN")
        self.assertEqual(cmp["median"]["state"], "UNKNOWN")
        self.assertEqual(cmp["threshold"], MATCH_THRESHOLD)
        self.assertEqual(cmp["threshold_status"], "UNVALIDATED_FRIEND_THRESHOLD")

    def test_median_agg_still_matches_genuine_like_window(self) -> None:
        """Genuine-like medians (~2–8) stay MATCH under median + thr 9.0."""
        distances = [(d, "Seif") for d in (1.94, 3.5, 5.0, 6.2, 7.94)]
        idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.state, IdentityState.MATCH)
        self.assertLess(idn.decision_distance or 99.0, 9.0)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.ACCEPT)

    def test_impostor_window2_min_accept_median_deny(self) -> None:
        """Reproduce VIGIL_IMPOSTOR_RETEST window #2: min ACCEPT vs median DENY.

        8 evals under thr (min L2≈8.02) then 26 impostor-like (~11.3–12.5);
        median ≈11.93, below_thr=8/34, disagree=True.
        """
        early = [
            8.5820,
            8.0188,
            8.1908,
            8.1908,
            8.6004,
            8.6004,
            8.4873,
            8.9375,
        ]
        late = [
            11.9489,
            11.8613,
            11.6829,
            11.0299,
            11.4998,
            11.9776,
            11.8148,
            11.9110,
            12.0857,
            12.2487,
            12.2846,
            12.5063,
            12.2533,
            12.2852,
            12.2195,
            12.4492,
            12.4492,
            12.3613,
            12.4342,
            12.0410,
            11.6833,
            11.9068,
            12.3523,
            12.2822,
            12.2822,
            11.5156,
        ]
        distances = [(d, "Seif") for d in early + late]
        self.assertEqual(len(distances), 34)
        min_idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MIN)
        med_idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertAlmostEqual(min_idn.best_distance or 0.0, 8.0188, places=4)
        self.assertAlmostEqual(min_idn.median_distance or 0.0, 11.9299, places=3)
        self.assertEqual(min_idn.n_below_threshold, 8)
        self.assertTrue(min_idn.min_median_disagreement)
        # min L2 8.0188 is now in the UNCERTAIN zone (6.0-9.0): no direct ACCEPT.
        self.assertEqual(min_idn.state, IdentityState.UNCERTAIN)
        self.assertEqual(med_idn.state, IdentityState.UNKNOWN)
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=min_idn).decision,
            E2EDecision.CHALLENGE1_REQUIRED,
        )
        self.assertEqual(
            route_after_pad_window(pad_state="REAL", identity=med_idn).decision,
            E2EDecision.DENY,
        )

    def test_threshold_remains_unvalidated_nine(self) -> None:
        self.assertEqual(MATCH_THRESHOLD, 9.0)
        idn = summarize_identity([(8.999, "A")], agg_policy=IDENTITY_AGG_MEDIAN)
        self.assertEqual(idn.threshold_status, "UNVALIDATED_FRIEND_THRESHOLD")

    def test_all_unknown_frames_deny(self) -> None:
        idn = summarize_identity([(10.6, "Seif"), (11.3, "Seif"), (10.0, "Seif")])
        self.assertEqual(idn.state, IdentityState.UNKNOWN)
        self.assertFalse(idn.min_median_disagreement)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "unknown_identity")


class PassiveModeRoutingTests(unittest.TestCase):
    def test_real_match_accepts(self) -> None:
        idn = summarize_identity([(4.0, "Seif")])
        raw = route_after_pad_window(pad_state="REAL", identity=idn)
        r = apply_passive_mode_route(raw)
        self.assertEqual(r.decision, E2EDecision.ACCEPT)

    def test_uncertain_match_denies_no_challenge(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        raw = route_after_pad_window(pad_state="UNCERTAIN", identity=idn)
        self.assertEqual(raw.decision, E2EDecision.CHALLENGE1_REQUIRED)
        r = apply_passive_mode_route(raw)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.phase, E2EPhase.DENY)
        self.assertEqual(r.reason, REASON_PASSIVE_PAD_UNCERTAIN)

    def test_spoof_unknown_and_unavailable_deny(self) -> None:
        for pad, dist in (("SPOOF", 4.0), ("REAL", 12.0)):
            idn = summarize_identity([(dist, "Seif")])
            r = apply_passive_mode_route(
                route_after_pad_window(pad_state=pad, identity=idn)
            )
            self.assertEqual(r.decision, E2EDecision.DENY, pad)
        idn = summarize_identity([])
        r = apply_passive_mode_route(
            route_after_pad_window(pad_state="REAL", identity=idn)
        )
        self.assertEqual(r.reason, "identity_unavailable")

    def test_invalid_is_immediate_deny_no_retry(self) -> None:
        idn = summarize_identity([(5.0, "Seif")])
        raw = route_after_pad_window(
            pad_state="INVALID", identity=idn, invalid_retry_count=0
        )
        self.assertEqual(raw.decision, E2EDecision.RETRY)
        r = apply_passive_mode_route(raw)
        self.assertEqual(r.decision, E2EDecision.DENY)
        self.assertEqual(r.reason, "no_face")


class ResearchChallenge1Tests(unittest.TestCase):
    def test_single_instruction_left_right_only(self) -> None:
        # Default is 1 step; --c1-steps 2 stays available.
        self.assertEqual(RESEARCH_C1_N_STEPS, 1)
        self.assertEqual(
            RESEARCH_C1_DIRECTIONS,
            (HeadDirection.LOOK_LEFT, HeadDirection.LOOK_RIGHT),
        )
        # UP/DOWN remain implemented for future research / production.
        self.assertIn(HeadDirection.LOOK_UP, list(HeadDirection))
        self.assertIn(HeadDirection.LOOK_DOWN, list(HeadDirection))
        seen: set[HeadDirection] = set()
        for _ in range(80):
            seq = sample_single_instruction()
            self.assertEqual(len(seq), 1)
            self.assertIn(seq[0], RESEARCH_C1_DIRECTIONS)
            self.assertNotIn(seq[0], (HeadDirection.LOOK_UP, HeadDirection.LOOK_DOWN))
            seen.add(seq[0])
        self.assertEqual(seen, set(RESEARCH_C1_DIRECTIONS))

    def test_research_config_defers_timer_until_spoken(self) -> None:
        cfg = research_challenge1_config(
            ResearchChallenge1Timing(step_timeout_ms=18000.0)
        )
        self.assertFalse(cfg.start_timer_on_instruct)
        self.assertEqual(cfg.thresholds.step_timeout_ms, 18000.0)
        self.assertGreaterEqual(RESEARCH_C1_STEP_TIMEOUT_MS, 15000.0)

        clock = {"t": 0.0}

        def now() -> float:
            return clock["t"]

        session = Challenge1Session(
            (HeadDirection.LOOK_LEFT,),
            config=cfg,
            clock=now,
        )
        # Provide baseline face until INSTRUCT
        from test_challenge1 import _lm

        lm = _lm(yaw=0.0, pitch=0.4)
        while session.phase == Challenge1Phase.BASELINE:
            clock["t"] += 0.1
            session.observe_detection(face_count=1, landmarks=lm, camera_ok=True)
        self.assertEqual(session.phase, Challenge1Phase.INSTRUCT)
        self.assertEqual(session._step.step_deadline, 0.0)
        # Long "TTS" interval must not timeout while still INSTRUCT
        clock["t"] += 30.0
        session.observe_detection(face_count=1, landmarks=lm, camera_ok=True)
        self.assertEqual(session.phase, Challenge1Phase.INSTRUCT)
        session.on_instruction_spoken()
        self.assertEqual(session.phase, Challenge1Phase.WAIT_MOVE)
        self.assertGreater(session._step.step_deadline, clock["t"])

    def test_production_default_still_arms_timer_on_instruct(self) -> None:
        cfg = Challenge1Config()  # production default
        self.assertTrue(cfg.start_timer_on_instruct)

    def test_wrong_direction_still_fails_under_research_config(self) -> None:
        from test_challenge1 import _lm

        cfg = research_challenge1_config()
        clock = {"t": 0.0}
        session = Challenge1Session(
            (HeadDirection.LOOK_LEFT,),
            config=cfg,
            clock=lambda: clock["t"],
        )
        lm0 = _lm(yaw=0.0, pitch=0.4)
        while session.phase == Challenge1Phase.BASELINE:
            clock["t"] += 0.1
            session.observe_detection(face_count=1, landmarks=lm0, camera_ok=True)
        session.on_instruction_spoken()
        # Move opposite of LOOK_LEFT
        lm_wrong = _lm(yaw=-0.25, pitch=0.4)
        clock["t"] += 0.05
        session.observe_detection(face_count=1, landmarks=lm_wrong, camera_ok=True)
        self.assertEqual(session.fail_reason.value, "WRONG_DIRECTION")

    def test_correct_direction_can_pass_step(self) -> None:
        from test_challenge1 import _lm

        cfg = research_challenge1_config(
            ResearchChallenge1Timing(hold_ms=100.0, step_timeout_ms=10000.0)
        )
        clock = {"t": 0.0}
        session = Challenge1Session(
            (HeadDirection.LOOK_RIGHT,),
            config=cfg,
            clock=lambda: clock["t"],
        )
        lm0 = _lm(yaw=0.0, pitch=0.4)
        while session.phase == Challenge1Phase.BASELINE:
            clock["t"] += 0.1
            session.observe_detection(face_count=1, landmarks=lm0, camera_ok=True)
        session.on_instruction_spoken()
        lm_ok = _lm(yaw=-0.25, pitch=0.4)  # LOOK_RIGHT = negative yaw
        for _ in range(5):
            clock["t"] += 0.05
            session.observe_detection(face_count=1, landmarks=lm_ok, camera_ok=True)
            if session.phase == Challenge1Phase.PASSED_STEP:
                break
        self.assertEqual(session.phase, Challenge1Phase.PASSED_STEP)
        session.advance_after_step_pass()
        self.assertEqual(session.phase, Challenge1Phase.REEVAL)

    def test_e2e_tool_uses_research_c1_not_production_runner(self) -> None:
        import live_research_e2e_auth as mod

        src = inspect.getsource(mod.run_session)
        self.assertIn("run_research_challenge1_interactive", src)
        self.assertNotIn("run_challenge1_interactive(", src)


class CalibrationEvidenceReproduceTests(unittest.TestCase):
    """Verify claimed genuine/impostor numbers from on-disk artifacts when present."""

    def test_genuine_jsonl_match_rate_and_window_medians(self) -> None:
        import json
        import statistics
        from datetime import datetime
        from pathlib import Path

        p = Path(__file__).resolve().parent / (
            "data/identity_calibration/"
            "session_GENUINE_genuine_A_20261024T121328Z.jsonl"
        )
        if not p.is_file():
            self.skipTest("genuine calibration JSONL not present")
        evals = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("type") == "eval" and o.get("marked"):
                evals.append(o)
        valid = [
            e
            for e in evals
            if e.get("face_decision") == "FACE_OK"
            and e.get("best_distance") is not None
            and not e.get("facenet_error")
        ]
        matched = [e for e in valid if float(e["best_distance"]) < 9.0]
        self.assertEqual(len(valid), 972)
        self.assertEqual(len(matched), 964)

        def parse_t(s: str) -> float:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

        valid_sorted = sorted(valid, key=lambda e: e["timestamp_utc"])
        windows: list[list] = []
        win_start = parse_t(valid_sorted[0]["timestamp_utc"])
        cur: list = []
        for e in valid_sorted:
            t = parse_t(e["timestamp_utc"])
            if t - win_start >= 5.0:
                if cur:
                    windows.append(cur)
                win_start = t
                cur = [e]
            else:
                cur.append(e)
        if cur:
            windows.append(cur)
        meds = [statistics.median(float(e["best_distance"]) for e in w) for w in windows]
        self.assertGreaterEqual(min(meds), 1.5)
        self.assertLessEqual(max(meds), 8.0)
        # All non-empty 5s windows MATCH under median agg @ thr 9.0
        for w in windows:
            distances = [(float(e["best_distance"]), "Seif") for e in w]
            idn = summarize_identity(distances, agg_policy=IDENTITY_AGG_MEDIAN)
            self.assertIn(idn.state, (IdentityState.MATCH, IdentityState.UNCERTAIN))
            self.assertTrue(idn.recognized)

    def test_impostor_retest_log_windows_2_to_10(self) -> None:
        import re
        import statistics
        from collections import defaultdict
        from pathlib import Path

        candidates = [
            Path.home() / "VIGIL_IMPOSTOR_RETEST.log",
            Path(__file__).resolve().parent / "VIGIL_IMPOSTOR_RETEST.log",
            Path(__file__).resolve().parent.parent / "VIGIL_IMPOSTOR_RETEST.log",
        ]
        log_path = next((p for p in candidates if p.is_file()), None)
        if log_path is None:
            self.skipTest("VIGIL_IMPOSTOR_RETEST.log not found")
        raw = log_path.read_bytes()
        # PowerShell redirects often write UTF-16 LE with BOM.
        if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
            text = raw.decode("utf-16")
        else:
            text = raw.decode("utf-8", errors="replace")
        eval_re = re.compile(
            r"FACENET_EVAL frame=#(\d+) window=#(\d+) "
            r"L2=([-0-9.]+) rec=(\w+) cand=(\S+) "
            r"emb_norm=([-0-9.]+) fresh=(\S+)"
        )
        by_win: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for m in eval_re.finditer(text):
            by_win[int(m.group(2))].append((float(m.group(3)), float(m.group(6))))
        self.assertIn(2, by_win)
        # Window 1 excluded as invalid per physical protocol.
        meds = []
        for w in range(2, 11):
            self.assertIn(w, by_win, f"missing impostor window #{w}")
            ds = [t[0] for t in by_win[w]]
            med = statistics.median(ds)
            meds.append(med)
            idn_min = summarize_identity([(d, "Seif") for d in ds], agg_policy=IDENTITY_AGG_MIN)
            idn_med = summarize_identity(
                [(d, "Seif") for d in ds], agg_policy=IDENTITY_AGG_MEDIAN
            )
            self.assertEqual(idn_med.state, IdentityState.UNKNOWN)
            if w == 2:
                self.assertEqual(idn_min.state, IdentityState.UNCERTAIN)
                self.assertAlmostEqual(min(ds), 8.0188, places=3)
                self.assertAlmostEqual(med, 11.93, places=2)
                self.assertEqual(idn_min.n_below_threshold, 8)
                self.assertEqual(len(ds), 34)
            else:
                # Remaining valid windows: both policies UNKNOWN
                self.assertEqual(idn_min.state, IdentityState.UNKNOWN)
        self.assertGreaterEqual(min(meds), 11.0)
        self.assertLessEqual(max(meds), 12.5)

        # Abrupt jump in window 2: frames around L2~8.9/norm~9.2 then ~11.9/13.4
        w2 = by_win[2]
        jump_idx = None
        for i in range(1, len(w2)):
            if abs(w2[i][0] - w2[i - 1][0]) >= 2.0 and abs(w2[i][1] - w2[i - 1][1]) >= 2.0:
                jump_idx = i
                break
        self.assertIsNotNone(jump_idx)
        assert jump_idx is not None
        self.assertLess(w2[jump_idx - 1][0], 9.0)
        self.assertGreater(w2[jump_idx][0], 11.0)
        # Duplicate consecutive (L2, norm) pairs exist — buffer reuse signal
        dups = sum(
            1
            for i in range(1, len(w2))
            if abs(w2[i][0] - w2[i - 1][0]) < 1e-6
            and abs(w2[i][1] - w2[i - 1][1]) < 1e-6
        )
        self.assertGreaterEqual(dups, 1)


class IdentityFreshnessAndResetTests(unittest.TestCase):
    def test_reset_clears_distances_and_identity_state(self) -> None:
        from live_research_e2e_auth import AttemptState, _reset_attempt
        from research_e2e_pad import FrozenPadWindowBuffer

        attempt = AttemptState()
        attempt.distances_in_window = [(2.5, "Seif"), (3.0, "Seif")]
        attempt.facenet_eval_diags = [{"l2": 2.5}]
        attempt.identity = summarize_identity(attempt.distances_in_window)
        attempt.last_decision = E2EDecision.ACCEPT
        attempt.phase = E2EPhase.ACCEPT
        attempt.last_facenet_frame_seq = 42
        attempt.last_evidence_freshness = "fresh"
        buf = FrozenPadWindowBuffer()
        buf.add(perf_t=0.0, eval_row=_usable_eval(0.99))
        _reset_attempt(attempt, buf)
        self.assertEqual(attempt.distances_in_window, [])
        self.assertEqual(attempt.facenet_eval_diags, [])
        self.assertIsNone(attempt.identity)
        self.assertEqual(attempt.phase, E2EPhase.COLLECTING_PAD)
        self.assertEqual(attempt.last_decision, E2EDecision.PENDING)
        self.assertEqual(attempt.last_evidence_freshness, "missing")
        self.assertIsNone(attempt.last_facenet_frame_seq)
        self.assertEqual(buf.n_frames(), 0)

    def test_zero_query_embedding_would_match_gallery_under_thr9(self) -> None:
        """Gallery contains a low-norm vector; ||0 - emb|| can be < 9.0."""
        from facenet_identity import (
            DEFAULT_ENROLLMENT_PATH,
            build_enrollment_index,
            load_enrollments,
            match_identity,
        )

        db = load_enrollments(DEFAULT_ENROLLMENT_PATH)
        if not (db.get("identities") or {}):
            self.skipTest("no local enrollments.json")
        idx = build_enrollment_index(db)
        m = match_identity([0.0] * 128, db, threshold=9.0, enrollment_index=idx)
        self.assertIsNotNone(m.best_distance)
        assert m.best_distance is not None
        self.assertLess(m.best_distance, 9.0)
        self.assertTrue(m.recognized)

    def test_research_min_query_norm_floor_is_defined(self) -> None:
        from live_research_e2e_auth import RESEARCH_MIN_QUERY_EMBED_NORM

        self.assertGreaterEqual(RESEARCH_MIN_QUERY_EMBED_NORM, 1.0)

    def test_stale_identity_not_carried_across_windows_without_new_distances(self) -> None:
        """Empty distance list → UNAVAILABLE → DENY (fail closed), not stale MATCH."""
        idn = summarize_identity([])
        self.assertEqual(idn.state, IdentityState.UNAVAILABLE)
        r = route_after_pad_window(pad_state="REAL", identity=idn)
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_person_change_after_accept_requires_new_window_evidence(self) -> None:
        """After ACCEPT, a new attempt must not reuse prior MATCH distances."""
        from live_research_e2e_auth import AttemptState, _apply_pad_route, _reset_attempt
        from research_e2e_pad import FrozenPadWindowBuffer

        attempt = AttemptState()
        buf = FrozenPadWindowBuffer()
        # Window 1: enough continuous MATCH evidence -> ACCEPT
        attempt.distances_in_window = [(2.58, "Seif")] * 5
        attempt.facenet_eval_diags = [
            {"frame_seq": i + 1, "l2": 2.58, "cand": "Seif"} for i in range(5)
        ]
        attempt.frame_seq = 5
        _apply_pad_route(attempt, buf, "REAL", 0.97, n_valid=5, n_frames=5)
        self.assertEqual(attempt.phase, E2EPhase.ACCEPT)
        self.assertEqual(attempt.distances_in_window, [])  # cleared on terminal
        # User presses R, new person (all high L2)
        _reset_attempt(attempt, buf)
        attempt.distances_in_window = [(10.6, "Seif"), (11.3, "Seif"), (10.0, "Seif")]
        attempt.facenet_eval_diags = [
            {"frame_seq": i + 1, "l2": d, "cand": "Seif"}
            for i, d in enumerate([10.6, 11.3, 10.0, 10.2, 10.4])
        ]
        attempt.frame_seq = 5
        _apply_pad_route(attempt, buf, "REAL", 0.96, n_valid=5, n_frames=5)
        self.assertEqual(attempt.phase, E2EPhase.DENY)
        self.assertEqual(attempt.last_reason, "unknown_identity")

    def test_early_single_match_continuity_blocks_accept(self) -> None:
        """Post-R-reset w#5/#6 pattern: one MATCH then invalids must not ACCEPT."""
        from live_research_e2e_auth import AttemptState, _apply_pad_route
        from research_e2e_pad import FrozenPadWindowBuffer

        attempt = AttemptState()
        buf = FrozenPadWindowBuffer()
        attempt.distances_in_window = [(7.92, "Seif")]
        attempt.facenet_eval_diags = [
            {"frame_seq": 106, "l2": 7.92, "cand": "Seif"}
        ]
        attempt.frame_seq = 129
        _apply_pad_route(attempt, buf, "REAL", 0.98, n_valid=5, n_frames=24)
        self.assertEqual(attempt.phase, E2EPhase.DENY)
        self.assertEqual(attempt.last_reason, "identity_unavailable")


class ApiMismatchSmokeTests(unittest.TestCase):
    def test_interrupt_is_set_property(self) -> None:
        flag = InterruptFlag()
        self.assertIsInstance(flag.is_set, bool)
        with self.assertRaises(TypeError):
            flag.is_set()  # type: ignore[operator]
        import live_research_e2e_auth as mod

        src = inspect.getsource(mod.run_session)
        self.assertIn("while not interrupt.is_set:", src)
        self.assertNotIn("interrupt.is_set()", src)

    def test_scrfd_uses_FaceDetector(self) -> None:
        import live_research_e2e_auth as mod

        src = inspect.getsource(mod.create_scrfd_detector)
        self.assertIn("FaceDetector()", src)
        self.assertNotIn(".create_detector(", src)

    def test_create_scrfd_detector_initializes(self) -> None:
        from live_research_e2e_auth import create_scrfd_detector

        det = create_scrfd_detector()
        self.assertTrue(callable(det.detect))


class SessionLoopSmokeTests(unittest.TestCase):
    class _FrameReader:
        def __init__(self, cap, **_kwargs):
            self.cap = cap
            self.seq = 0

        def read(self):
            ok, frame = self.cap.read()
            self.seq += 1
            return ok, frame ^ (self.seq % 256), self.seq

        def release(self):
            self.cap.release()

        def get(self, prop):
            return self.cap.get(prop)

    def setUp(self):
        ui = patch("session_shutdown._OPENCV_UI_CLOSED", False)
        ui.start()
        self.addCleanup(ui.stop)

    class _StubDisplayLoop:
        def __init__(self, **kwargs):
            pass

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def suspend(self) -> None:
            return None

        def resume(self) -> None:
            return None

        def publish(self, snap) -> None:
            return None

    def test_real_match_accepts_without_challenge1(self) -> None:
        import live_research_e2e_auth as mod

        frame = np.random.default_rng(0).integers(40, 200, (240, 320, 3), dtype=np.uint8)
        face = SimpleNamespace(
            x1=20, y1=20, x2=200, y2=200, confidence=0.9, bbox=(20, 20, 200, 200)
        )
        det = SimpleNamespace(
            face_count=1,
            decision=SimpleNamespace(value="FACE_OK"),
            faces=(face,),
        )
        fake_cap = MagicMock()
        fake_cap.read.return_value = (True, frame)
        fas = SimpleNamespace(
            error=None,
            predicted_class=SimpleNamespace(value="REAL"),
            real_score_avg=0.995,
            spoof_score_combined=0.005,
        )
        match = SimpleNamespace(
            error=None,
            best_distance=5.0,
            recognized=True,
            best_identity_candidate="Seif",
            identity="Seif",
        )
        fake_detector = MagicMock()
        fake_detector.detect.return_value = det
        fake_fasnet = MagicMock()
        fake_fasnet.analyze_full_frame.return_value = fas
        fake_fasnet.warm_up.return_value = None
        fake_fasnet.init_ms = 1.0
        fake_facenet = MagicMock()
        fake_facenet.warm_up.return_value = None
        fake_facenet.init_ms = 1.0
        pipeline = MagicMock()
        pipeline.fasnet = fake_fasnet
        pipeline.facenet = fake_facenet
        pipeline.enrollments = {"identities": {"Seif": {"embeddings": [[0.1] * 128]}}}
        pipeline.enrollment_index = {"matrices": {}, "display_names": {}}
        pipeline.warm_up.return_value = {"fasnet_init_ms": 1.0, "facenet_init_ms": 1.0}

        from research_facenet_evidence import ResearchFaceNetEvidence

        valid_ev = ResearchFaceNetEvidence(
            status="valid",
            reason="ok",
            embedding=(np.ones(128) * 0.5).tolist(),
            embed_norm=5.657,
            opencv_confidence=0.9,
            opencv_has_eyes=True,
            opencv_facial_area={"w": 80, "h": 80},
            crop_mean=100.0,
            crop_std=40.0,
            inference_ms=1.0,
        )

        interrupt = InterruptFlag()
        c1_started = {"n": 0}
        keys = {"n": 0}

        def poll(_ms=1):
            keys["n"] += 1
            if keys["n"] > 80:
                return ord("q")
            return -1

        def fast_window(self, *, perf_t, eval_row):
            if self.window_t0_perf is None:
                self.window_t0_perf = perf_t
            self.frames.append(eval_row)
            if len(self.frames) >= 6:
                d = self.decide_current()
                self.reset()
                return d
            return None

        def fake_c1(*_a, **_k):
            c1_started["n"] += 1
            return SimpleNamespace(
                succeeded_gesture=True,
                wall_ms=1.0, step_results=[], binding_session_id=_k["binding_session_id"],
                fail_reason=Challenge1FailReason.NONE,
                outcome=None,
            )

        args = SimpleNamespace(
            enrollment_db=MagicMock(),
            camera=0,
            min_interval_ms=0.0,
            no_tts=True,
            attempt_log_dir=None,
            c1_timeout_ms=18000.0,
            c1_baseline_ms=700.0,
            c1_hold_ms=400.0,
            c1_post_speech_pause_s=0.0,
            facenet_window_agg=IDENTITY_AGG_MIN,
            facenet_diag_opencv=False,
            facenet_diag_capture_dir=None,
            facenet_diag_capture_mode="suspect",
        )
        enroll_db = {
            "identities": {"Seif": {"embeddings": [[0.1] * 128], "display_name": "Seif"}}
        }

        with (
            patch.object(mod, "create_scrfd_detector", return_value=fake_detector),
            patch.object(mod, "FriendAuthPipeline", return_value=pipeline),
            patch.object(mod, "load_live_enrollments", return_value=enroll_db),
            patch.object(mod, "identity_embedding_count", return_value=1),
            patch.object(mod, "_open_camera", return_value=fake_cap),
            patch.object(mod, "LatestFrameReader", self._FrameReader),
            patch.object(mod, "run_research_challenge1_interactive", side_effect=fake_c1),
            patch.object(mod, "match_identity", return_value=match),
            patch.object(mod, "evaluate_research_facenet_evidence", return_value=valid_ev),
            patch.object(mod, "nearest_gallery_hit", return_value=SimpleNamespace(
                gallery_index=0, gallery_norm=10.0, distance=5.0, identity_id="Seif", n_gallery=1
            )),
            patch.object(mod.cv2, "namedWindow"),
            patch.object(mod.cv2, "imshow"),
            patch.object(mod.cv2, "destroyAllWindows"),
            patch.object(mod, "poll_key_code", side_effect=poll),
            patch.object(mod, "preview_window_closed", return_value=False),
            patch.object(FrozenPadWindowBuffer, "add", fast_window),
            patch.object(mod, "frame_is_usable", return_value=True),
            patch.object(mod, "ResearchDisplayLoop", self._StubDisplayLoop),
        ):
            args.pad_backend = getattr(self, 'pad_backend', 'fasnet')  # fake-model runner path
            code = mod.run_session(args, interrupt)

        self.assertEqual(code, 0)
        self.assertEqual(c1_started["n"], 0)  # no Challenge 1 on REAL+MATCH
        if args.pad_backend == 'hypoc':
            fake_fasnet.analyze_full_frame.assert_not_called()
        else:
            self.assertGreaterEqual(fake_fasnet.analyze_full_frame.call_count, 5)

    def test_smoke_run_does_not_touch_default_sessions_jsonl(self) -> None:
        from datetime import datetime, timezone

        from attempt_logger import DEFAULT_LOG_DIR

        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = DEFAULT_LOG_DIR / f"sessions_{day}.jsonl"
        size_before = path.stat().st_size if path.exists() else None
        mtime_before = path.stat().st_mtime if path.exists() else None
        self.test_real_match_accepts_without_challenge1()
        if size_before is None:
            self.assertFalse(path.exists())
        else:
            st = path.stat()
            self.assertEqual(st.st_size, size_before)
            self.assertEqual(st.st_mtime, mtime_before)

    def test_uncertain_match_starts_challenge1(self) -> None:
        import live_research_e2e_auth as mod

        frame = np.random.default_rng(1).integers(40, 200, (240, 320, 3), dtype=np.uint8)
        face = SimpleNamespace(
            x1=20, y1=20, x2=200, y2=200, confidence=0.9, bbox=(20, 20, 200, 200)
        )
        det = SimpleNamespace(
            face_count=1,
            decision=SimpleNamespace(value="FACE_OK"),
            faces=(face,),
        )
        fake_cap = MagicMock()
        fake_cap.read.return_value = (True, frame)
        # Median ~0.90 → UNCERTAIN under 0.95/0.85 frozen gates
        fas = SimpleNamespace(
            error=None,
            predicted_class=SimpleNamespace(value="REAL"),
            real_score_avg=0.90,
            spoof_score_combined=0.10,
        )
        match = SimpleNamespace(
            error=None,
            best_distance=5.0,
            recognized=True,
            best_identity_candidate="Seif",
            identity="Seif",
        )
        fake_detector = MagicMock()
        fake_detector.detect.return_value = det
        fake_fasnet = MagicMock()
        fake_fasnet.analyze_full_frame.return_value = fas
        fake_fasnet.init_ms = 1.0
        fake_facenet = MagicMock()
        fake_facenet.init_ms = 1.0
        pipeline = MagicMock()
        pipeline.fasnet = fake_fasnet
        pipeline.facenet = fake_facenet
        pipeline.enrollments = {"identities": {"Seif": {"embeddings": [[0.1] * 128]}}}
        pipeline.enrollment_index = {"matrices": {}, "display_names": {}}
        pipeline.warm_up.return_value = {"fasnet_init_ms": 1.0, "facenet_init_ms": 1.0}

        from research_facenet_evidence import ResearchFaceNetEvidence

        valid_ev = ResearchFaceNetEvidence(
            status="valid",
            reason="ok",
            embedding=(np.ones(128) * 0.5).tolist(),
            embed_norm=5.657,
            opencv_confidence=0.9,
            opencv_has_eyes=True,
            opencv_facial_area={"w": 80, "h": 80},
            crop_mean=100.0,
            crop_std=40.0,
            inference_ms=1.0,
        )

        interrupt = InterruptFlag()
        c1_started = {"n": 0}

        polls = 0

        def poll(_ms=1):
            nonlocal polls
            polls += 1
            return ord("q") if polls > 80 else -1

        def fast_window(self, *, perf_t, eval_row):
            if self.window_t0_perf is None:
                self.window_t0_perf = perf_t
            self.frames.append(eval_row)
            if len(self.frames) >= 6:
                d = self.decide_current()
                self.reset()
                return d
            return None

        def fake_c1(*_a, **_k):
            c1_started["n"] += 1
            interrupt.set()
            return SimpleNamespace(
                succeeded_gesture=True,
                wall_ms=1.0, step_results=[], binding_session_id=_k["binding_session_id"],
                fail_reason=Challenge1FailReason.NONE,
                outcome=SimpleNamespace(
                    decision=SimpleNamespace(value="ACCEPT"), reason="diag"
                ),
            )

        args = SimpleNamespace(
            enrollment_db=MagicMock(),
            camera=0,
            min_interval_ms=0.0,
            no_tts=True,
            attempt_log_dir=None,
            c1_timeout_ms=18000.0,
            c1_baseline_ms=700.0,
            c1_hold_ms=400.0,
            c1_post_speech_pause_s=0.0,
            facenet_window_agg=IDENTITY_AGG_MIN,
            facenet_diag_opencv=False,
            facenet_diag_capture_dir=None,
            facenet_diag_capture_mode="suspect",
        )
        enroll_db = {
            "identities": {"Seif": {"embeddings": [[0.1] * 128], "display_name": "Seif"}}
        }

        with (
            patch.object(mod, "create_scrfd_detector", return_value=fake_detector),
            patch.object(mod, "FriendAuthPipeline", return_value=pipeline),
            patch.object(mod, "load_live_enrollments", return_value=enroll_db),
            patch.object(mod, "identity_embedding_count", return_value=1),
            patch.object(mod, "_open_camera", return_value=fake_cap),
            patch.object(mod, "LatestFrameReader", self._FrameReader),
            patch.object(mod, "run_research_challenge1_interactive", side_effect=fake_c1),
            patch.object(mod, "match_identity", return_value=match),
            patch.object(mod, "evaluate_research_facenet_evidence", return_value=valid_ev),
            patch.object(mod, "nearest_gallery_hit", return_value=SimpleNamespace(
                gallery_index=0, gallery_norm=10.0, distance=5.0, identity_id="Seif", n_gallery=1
            )),
            patch.object(mod.cv2, "namedWindow"),
            patch.object(mod.cv2, "imshow"),
            patch.object(mod.cv2, "destroyAllWindows"),
            patch.object(mod, "poll_key_code", side_effect=poll),
            patch.object(mod, "preview_window_closed", return_value=False),
            patch.object(FrozenPadWindowBuffer, "add", fast_window),
            patch.object(mod, "frame_is_usable", return_value=True),
        ):
            args.pad_backend = getattr(self, 'pad_backend', 'fasnet')  # fake-model runner path
            code = mod.run_session(args, interrupt)

        self.assertEqual(code, 0)
        self.assertGreaterEqual(c1_started["n"], 1)


if __name__ == "__main__":
    unittest.main()
