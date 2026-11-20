"""2-step research Challenge 1, per-step prompts, and the same-person gate."""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import research_e2e_challenge1 as c1mod
from challenge1_pose import HeadDirection
from fasnet_decision_policy import FasNetLivenessState
from fasnet_liveness import FasNetClass
from research_e2e_challenge1 import (
    RESEARCH_C1_DIRECTIONS,
    ResearchChallenge1Timing,
    fixed_instruction_sequence_research,
    run_research_challenge1_interactive,
    sample_instruction_sequence_research,
)
from research_e2e_decision import (
    E2EDecision,
    E2EPhase,
    enforce_same_identity_after_c1,
    route_after_pad_window,
    summarize_identity,
)

L, R = HeadDirection.LOOK_LEFT, HeadDirection.LOOK_RIGHT


class SequenceSamplerTests(unittest.TestCase):
    def test_two_steps_are_distinct_left_right_in_both_orders(self) -> None:
        seen = set()
        for _ in range(120):
            seq = sample_instruction_sequence_research(2)
            self.assertEqual(len(seq), 2)
            self.assertNotEqual(seq[0], seq[1])
            self.assertEqual(set(seq), set(RESEARCH_C1_DIRECTIONS))
            seen.add(seq)
        self.assertEqual(seen, {(L, R), (R, L)})

    def test_one_step_still_works(self) -> None:
        for _ in range(40):
            seq = sample_instruction_sequence_research(1)
            self.assertEqual(len(seq), 1)
            self.assertIn(seq[0], RESEARCH_C1_DIRECTIONS)

    def test_invalid_step_counts_rejected(self) -> None:
        for n in (0, 3, -1):
            with self.assertRaises(ValueError):
                sample_instruction_sequence_research(n)

    def test_fixed_sequence_is_deterministic_left_right(self) -> None:
        self.assertEqual(fixed_instruction_sequence_research(1), (L,))
        self.assertEqual(fixed_instruction_sequence_research(2), (L, R))


class _FirstChoiceRng:
    """Deterministic rng: always picks the first candidate."""

    def choice(self, seq):
        return list(seq)[0]


def _landmarks(yaw: float) -> np.ndarray:
    # iod=2, eye_mid=(0,0), face_h=2 -> yaw proxy == nose_x / 2
    return np.array(
        [[-1, 0], [1, 0], [yaw * 2.0, 1.0], [-0.8, 2.0], [0.8, 2.0]],
        dtype=np.float64,
    )


class _World:
    """Fake camera + detector driven by the prompts the session emits."""

    def __init__(self) -> None:
        self.yaw = 0.0
        self.reads = 0
        self._frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def read(self):
        self.reads += 1
        if self.reads > 2000:
            raise RuntimeError("dry-run did not terminate")
        time.sleep(0.002)  # let hold_ms elapse
        return True, self._frame  # reused: HUD drawing mutating it is harmless

    def detect(self, _frame):
        face = SimpleNamespace(
            landmarks=_landmarks(self.yaw), x1=100, y1=100, x2=300, y2=300
        )
        return SimpleNamespace(face_count=1, faces=[face])


class PerStepPromptDryRunTests(unittest.TestCase):
    def _run(self, n_steps: int):
        world = _World()
        prompts: list[tuple[int, int, HeadDirection]] = []
        spoken: list[str] = []
        hud_listen: list[str] = []
        yaw_for = {L: 0.3, R: -0.3}  # subject-centric: LEFT=+yaw, RIGHT=-yaw

        def on_prompt(i, n, d, seq):
            self.assertEqual(seq, (L, R)[:n])  # full plan visible at every step
            prompts.append((i, n, d))
            world.yaw = yaw_for[d]  # subject performs the prompted move

        real_hud = c1mod.draw_research_challenge1_hud

        def spy_hud(frame, hud, *, listen_mode=False, **kw):
            if listen_mode:
                hud_listen.append(hud.current_instruction)
            return real_hud(frame, hud, listen_mode=listen_mode, **kw)

        identity = SimpleNamespace(
            error=None,
            recognized=True,
            identity="Seif",
            display_name="Seif",
            best_identity_candidate="Seif",
        )
        fasnet = SimpleNamespace(predicted_class=FasNetClass.REAL)
        pipeline = SimpleNamespace(
            face_detector=SimpleNamespace(detect=world.detect),
            fasnet_policy=None,
            process_verified_frame=lambda _f: SimpleNamespace(
                fasnet=fasnet,
                identity=identity,
                detection=SimpleNamespace(face_count=1),
                outcome=None,
            ),
        )
        timing = ResearchChallenge1Timing(
            step_timeout_ms=5000.0,
            baseline_ms=0.0,
            hold_ms=1.0,
            post_speech_pause_s=0.0,
            step_pause_s=0.0,
        )
        with patch.object(c1mod.cv2, "imshow"), patch.object(
            c1mod.cv2, "waitKey", return_value=-1
        ), patch.object(
            c1mod, "speak_instruction", side_effect=lambda t, **k: spoken.append(t)
        ), patch.object(
            c1mod, "draw_research_challenge1_hud", side_effect=spy_hud
        ), patch.object(
            c1mod,
            "evaluate_fasnet_policy",
            return_value=SimpleNamespace(auth_liveness_state=FasNetLivenessState.REAL),
        ):
            result = run_research_challenge1_interactive(
                pipeline,
                SimpleNamespace(read=world.read),
                expected_identity="Seif",
                timing=timing,
                speak=True,
                n_steps=n_steps,
                rng=_FirstChoiceRng(),
                on_prompt=on_prompt,
            )
        return result, prompts, spoken, hud_listen

    def test_two_steps_each_get_own_spoken_and_visual_prompt_in_order(self) -> None:
        result, prompts, spoken, hud_listen = self._run(2)
        self.assertEqual(result.instructions, (L, R))
        self.assertTrue(result.succeeded_gesture)
        # one on_prompt per step, correct index/total/direction, in order
        self.assertEqual(prompts, [(0, 2, L), (1, 2, R)])
        # one spoken prompt per step, in order
        self.assertEqual(spoken, ["Look left", "Look right"])
        # visual LISTEN banner shown for each step's own instruction
        self.assertIn("LOOK_LEFT", hud_listen)
        self.assertIn("LOOK_RIGHT", hud_listen)
        self.assertLess(hud_listen.index("LOOK_LEFT"), hud_listen.index("LOOK_RIGHT"))

    def test_one_step_single_prompt(self) -> None:
        result, prompts, spoken, _ = self._run(1)
        self.assertEqual(result.instructions, (L,))
        self.assertTrue(result.succeeded_gesture)
        self.assertEqual(prompts, [(0, 1, L)])
        self.assertEqual(spoken, ["Look left"])


class InterStepPauseTests(unittest.TestCase):
    def test_two_step_pause_before_second_prompt(self) -> None:
        t = {"now": 0.0}
        events: list[tuple[float, str]] = []

        def clock() -> float:
            return t["now"]

        def advance(dt: float) -> None:
            t["now"] += dt

        world = _World()
        prompts: list[int] = []
        spoken: list[str] = []
        yaw_for = {L: 0.3, R: -0.3}

        def on_prompt(i, n, d, seq):
            events.append((t["now"], f"prompt_{i}"))
            prompts.append(i)
            world.yaw = yaw_for[d]

        def speak(text, **kw):
            events.append((t["now"], f"speak:{text}"))
            spoken.append(text)
            advance(0.5)

        timing = ResearchChallenge1Timing(
            step_timeout_ms=5000.0,
            baseline_ms=0.0,
            hold_ms=0.0,
            post_speech_pause_s=0.0,
            step_pause_s=2.5,
        )
        pipeline = SimpleNamespace(
            face_detector=SimpleNamespace(detect=world.detect),
            fasnet_policy=None,
            process_verified_frame=lambda _f: SimpleNamespace(
                fasnet=SimpleNamespace(predicted_class=FasNetClass.REAL),
                identity=SimpleNamespace(
                    error=None,
                    recognized=True,
                    identity="Seif",
                    display_name="Seif",
                    best_identity_candidate="Seif",
                ),
                detection=SimpleNamespace(face_count=1),
                outcome=None,
            ),
        )
        with patch.object(c1mod.cv2, "imshow"), patch.object(
            c1mod.cv2, "waitKey", return_value=-1
        ), patch.object(c1mod, "speak_instruction", side_effect=speak), patch.object(
            c1mod,
            "evaluate_fasnet_policy",
            return_value=SimpleNamespace(auth_liveness_state=FasNetLivenessState.REAL),
        ):
            # Run in a thread-like manual pump: patch world to advance clock each read
            orig_read = world.read

            def read_adv():
                advance(0.05)
                return orig_read()

            cap = SimpleNamespace(read=read_adv)
            result = run_research_challenge1_interactive(
                pipeline,
                cap,
                timing=timing,
                speak=True,
                n_steps=2,
                rng=_FirstChoiceRng(),
                on_prompt=on_prompt,
                clock=clock,
            )
        self.assertTrue(result.succeeded_gesture)
        self.assertEqual(prompts, [0, 1])
        prompt_times = [e[0] for e in events if e[1].startswith("prompt_")]
        self.assertGreaterEqual(prompt_times[1] - prompt_times[0], 2.5)
        self.assertEqual(spoken, ["Look left", "Look right"])
        for i in range(1, len(events)):
            if events[i][1].startswith("speak:") and events[i - 1][1].startswith(
                "speak:"
            ):
                self.assertGreater(events[i][0], events[i - 1][0])

    def test_pause_zero_keeps_back_to_back_prompts_fast(self) -> None:
        t = {"now": 0.0}

        def clock() -> float:
            return t["now"]

        world = _World()
        prompt_times: list[float] = []
        yaw_for = {L: 0.3, R: -0.3}

        def on_prompt(i, n, d, seq):
            prompt_times.append(t["now"])
            world.yaw = yaw_for[d]

        def read_adv():
            t["now"] += 0.002
            return world.read()

        cap = SimpleNamespace(read=read_adv)
        timing = ResearchChallenge1Timing(
            step_timeout_ms=5000.0,
            baseline_ms=0.0,
            hold_ms=1.0,
            post_speech_pause_s=0.0,
            step_pause_s=0.0,
        )
        pipeline = SimpleNamespace(
            face_detector=SimpleNamespace(detect=world.detect),
            fasnet_policy=None,
            process_verified_frame=lambda _f: SimpleNamespace(
                fasnet=SimpleNamespace(predicted_class=FasNetClass.REAL),
                identity=SimpleNamespace(
                    error=None,
                    recognized=True,
                    identity="Seif",
                    display_name="Seif",
                    best_identity_candidate="Seif",
                ),
                detection=SimpleNamespace(face_count=1),
                outcome=None,
            ),
        )
        with patch.object(c1mod.cv2, "imshow"), patch.object(
            c1mod.cv2, "waitKey", return_value=-1
        ), patch.object(c1mod, "speak_instruction", side_effect=lambda tx, **k: None), patch.object(
            c1mod,
            "evaluate_fasnet_policy",
            return_value=SimpleNamespace(auth_liveness_state=FasNetLivenessState.REAL),
        ):
            run_research_challenge1_interactive(
                pipeline,
                cap,
                timing=timing,
                speak=True,
                n_steps=2,
                rng=_FirstChoiceRng(),
                on_prompt=on_prompt,
                clock=clock,
            )
        self.assertEqual(len(prompt_times), 2)
        self.assertLess(prompt_times[1] - prompt_times[0], 2.0)


class SameIdentityGateTests(unittest.TestCase):
    def _post_c1_accept_route(self, name: str):
        idn = summarize_identity([(2.58, name)] * 5)
        route = route_after_pad_window(
            pad_state="REAL", identity=idn, post_challenge1=True
        )
        self.assertEqual(route.decision, E2EDecision.ACCEPT)
        return idn, route

    def test_same_person_keeps_accept(self) -> None:
        idn, route = self._post_c1_accept_route("Seif")
        out = enforce_same_identity_after_c1(
            route, identity=idn, expected_identity="Seif", post_challenge1=True
        )
        self.assertIs(out, route)

    def test_different_enrolled_person_denied(self) -> None:
        idn, route = self._post_c1_accept_route("Friend2")
        out = enforce_same_identity_after_c1(
            route, identity=idn, expected_identity="Seif", post_challenge1=True
        )
        self.assertEqual(out.decision, E2EDecision.DENY)
        self.assertEqual(out.phase, E2EPhase.DENY)
        self.assertEqual(out.reason, "identity_changed_after_c1")

    def test_missing_expected_identity_fails_closed(self) -> None:
        idn, route = self._post_c1_accept_route("Seif")
        out = enforce_same_identity_after_c1(
            route, identity=idn, expected_identity=None, post_challenge1=True
        )
        self.assertEqual(out.decision, E2EDecision.DENY)

    def test_direct_accept_without_c1_untouched(self) -> None:
        idn = summarize_identity([(2.58, "Friend2")] * 5)
        route = route_after_pad_window(pad_state="REAL", identity=idn)
        out = enforce_same_identity_after_c1(
            route, identity=idn, expected_identity=None, post_challenge1=False
        )
        self.assertIs(out, route)

    def test_runner_same_person_accept_and_different_person_deny(self) -> None:
        from live_research_e2e_auth import AttemptState, _apply_pad_route
        from research_e2e_pad import FrozenPadWindowBuffer

        def run(window_name: str) -> AttemptState:
            attempt = AttemptState()
            attempt.post_challenge1 = True
            attempt.expected_identity = "Seif"
            attempt.distances_in_window = [(2.58, window_name)] * 5
            attempt.facenet_eval_diags = [
                {"frame_seq": i + 1, "l2": 2.58, "cand": window_name}
                for i in range(5)
            ]
            attempt.frame_seq = 5
            _apply_pad_route(
                attempt, FrozenPadWindowBuffer(), "REAL", 0.97, n_valid=5, n_frames=5
            )
            return attempt

        ok = run("Seif")
        self.assertEqual(ok.phase, E2EPhase.ACCEPT)
        bad = run("Friend2")
        self.assertEqual(bad.phase, E2EPhase.DENY)
        self.assertEqual(bad.last_decision, E2EDecision.DENY)
        self.assertEqual(bad.last_reason, "identity_changed_after_c1")
        self.assertIsNotNone(bad.final_at_utc)


class CliFlagTests(unittest.TestCase):
    def test_c1_steps_flag_default_one_and_choices(self) -> None:
        from live_research_e2e_auth import build_arg_parser

        p = build_arg_parser()
        self.assertEqual(p.parse_args([]).c1_steps, 1)
        self.assertEqual(p.parse_args(["--c1-steps", "2"]).c1_steps, 2)
        with self.assertRaises(SystemExit):
            p.parse_args(["--c1-steps", "3"])


class PostC1FusionRouteTests(unittest.TestCase):
    def test_post_c1_uncertain_match_accepts_with_reason(self) -> None:
        idn = summarize_identity([(2.58, "Seif")] * 5)
        r = route_after_pad_window(
            pad_state="UNCERTAIN", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.ACCEPT)
        self.assertEqual(r.reason, "post_c1_fusion_gesture_ok_not_spoof_match")
        self.assertEqual(r.next_action, "accept_face_stage_research_only")

    def test_post_c1_spoof_denies(self) -> None:
        idn = summarize_identity([(2.58, "Seif")] * 5)
        r = route_after_pad_window(
            pad_state="SPOOF", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_post_c1_unknown_identity_denies(self) -> None:
        idn = summarize_identity([(12.0, "Seif")] * 5)
        r = route_after_pad_window(
            pad_state="UNCERTAIN", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.DENY)

    def test_pre_c1_uncertain_match_still_requires_c1(self) -> None:
        idn = summarize_identity([(2.58, "Seif")] * 5)
        r = route_after_pad_window(pad_state="UNCERTAIN", identity=idn)
        self.assertEqual(r.decision, E2EDecision.CHALLENGE1_REQUIRED)

    def test_fusion_accept_downgraded_when_identity_differs(self) -> None:
        idn = summarize_identity([(2.58, "Friend2")] * 5)
        r = route_after_pad_window(
            pad_state="UNCERTAIN", identity=idn, post_challenge1=True
        )
        self.assertEqual(r.decision, E2EDecision.ACCEPT)
        out = enforce_same_identity_after_c1(
            r, identity=idn, expected_identity="Seif", post_challenge1=True
        )
        self.assertEqual(out.decision, E2EDecision.DENY)
        self.assertEqual(out.reason, "identity_changed_after_c1")

    def test_research_config_identity_not_decisive(self) -> None:
        from research_e2e_challenge1 import research_challenge1_config

        self.assertFalse(research_challenge1_config().reeval_identity_decisive)
        self.assertEqual(c1mod.RESEARCH_C1_N_STEPS, 1)

    def test_telemetry_default_steps_one(self) -> None:
        from attempt_telemetry import AttemptTelemetry

        self.assertEqual(AttemptTelemetry().c1_steps, 1)


if __name__ == "__main__":
    unittest.main()
