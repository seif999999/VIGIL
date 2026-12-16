"""Challenge 1 runner for LOCAL research E2E only.

Differs from production ``challenge1_runner``:
  - Exactly one randomized instruction from LOOK_LEFT / LOOK_RIGHT
    (LOOK_UP / LOOK_DOWN remain implemented but are not selected here)
  - Blocking TTS finishes before the movement response window starts
  - Longer configurable timeouts (research-mode)
  - Clearer LISTEN / MOVE HUD

Does not change default live_friend_auth Challenge 1 behavior.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from auth_pipeline import FriendAuthPipeline
from challenge1_pose import HeadDirection, PoseThresholds, pose_from_landmarks
from challenge1_runner import draw_challenge1_hud
from session_shutdown import interruptible_sleep
from challenge1_session import (
    Challenge1Config,
    Challenge1HudState,
    Challenge1Phase,
    Challenge1Result,
    Challenge1Session,
)
from challenge1_tts import speak_instruction
from research_e2e_perf import LatestFrameReader, read_fresh_frame, unpack_camera_read
from fasnet_decision_policy import evaluate_fasnet_policy

# Research-mode defaults (physical testing — not production).
RESEARCH_C1_N_STEPS = 1  # default: one-step challenge; --c1-steps 2 still works
RESEARCH_C1_MAX_STEPS = 2
RESEARCH_C1_STEP_TIMEOUT_MS = 18000.0
RESEARCH_C1_BASELINE_MS = 700.0
RESEARCH_C1_HOLD_MS = 400.0
RESEARCH_C1_POST_SPEECH_PAUSE_S = 0.35
RESEARCH_C1_STEP_PAUSE_S_DEFAULT = 2.5
RESEARCH_C1_RECENTER_BETWEEN_STEPS_DEFAULT = False
RESEARCH_C1_INTER_STEP_RECENTER_MAX_ABS_YAW = 0.1
RESEARCH_C1_INTER_STEP_RECENTER_TIMEOUT_S = 8.0

# Active research selection pool only. LOOK_UP / LOOK_DOWN stay in
# HeadDirection + pose validation for future experiments / production.
RESEARCH_C1_DIRECTIONS: tuple[HeadDirection, ...] = (
    HeadDirection.LOOK_LEFT,
    HeadDirection.LOOK_RIGHT,
)


@dataclass
class C1RuleSetRunConfig:
    """Optional S2 B2/S2+ dual verdict wiring (--mode random only)."""

    rules: str = "plus"
    shadow: bool = False
    same_face_enabled: bool = True
    expected_identity: str | None = None
    enrollment_index: dict | None = None
    enrollments: dict | None = None
    onnx_fwd: object | None = None
    identity_backend: str = "arcface"
    arcface: object | None = None
    same_face_max: float = 9.0
    distance_metric: str = "l2"
    gallery_matrices: dict | None = None
    disabled_rules: frozenset[str] = frozenset()


def _shadow_live_abort_reason(reason: str | None) -> str | None:
    """Shadow: drop same-face aborts (denied at finalize); keep shared capture aborts."""
    if reason and "face_changed" in reason.lower():
        return None
    return reason


@dataclass
class ResearchChallenge1Run:
    """C1 interactive run with attempt session binding (research E2E)."""

    binding_session_id: str
    result: Challenge1Result
    step_results: list[dict[str, object]]
    wall_ms: float
    dual_verdict: object | None = None

    @property
    def succeeded_gesture(self) -> bool:
        return bool(self.result.succeeded_gesture)

    @property
    def fail_reason(self):
        return self.result.fail_reason

    @property
    def outcome(self):
        return self.result.outcome

    @property
    def instructions(self) -> tuple[HeadDirection, ...]:
        return self.result.instructions


@dataclass(frozen=True)
class ResearchChallenge1Timing:
    step_timeout_ms: float = RESEARCH_C1_STEP_TIMEOUT_MS
    baseline_ms: float = RESEARCH_C1_BASELINE_MS
    hold_ms: float = RESEARCH_C1_HOLD_MS
    post_speech_pause_s: float = RESEARCH_C1_POST_SPEECH_PAUSE_S
    step_pause_s: float = RESEARCH_C1_STEP_PAUSE_S_DEFAULT
    recenter_between_steps: bool = RESEARCH_C1_RECENTER_BETWEEN_STEPS_DEFAULT
    recenter_max_abs_yaw: float = RESEARCH_C1_INTER_STEP_RECENTER_MAX_ABS_YAW
    recenter_timeout_s: float = RESEARCH_C1_INTER_STEP_RECENTER_TIMEOUT_S

    def max_wall_s(self, n_steps: int) -> float:
        """Worst-case wall time (move windows + baselines + inter-step guards)."""
        n = max(1, int(n_steps))
        move = n * (self.step_timeout_ms / 1000.0)
        base = n * (self.baseline_ms / 1000.0)
        gaps = max(0, n - 1) * max(0.0, self.step_pause_s)
        recenters = (
            max(0, n - 1) * self.recenter_timeout_s
            if self.recenter_between_steps
            else 0.0
        )
        return move + base + gaps + recenters


def research_challenge1_config(
    timing: ResearchChallenge1Timing | None = None,
    *,
    fail_on_wrong_direction: bool = True,
) -> Challenge1Config:
    t = timing or ResearchChallenge1Timing()
    return Challenge1Config(
        thresholds=PoseThresholds(
            hold_ms=t.hold_ms,
            step_timeout_ms=t.step_timeout_ms,
        ),
        baseline_ms=t.baseline_ms,
        start_timer_on_instruct=False,  # arm move timer only after TTS
        reeval_identity_decisive=False,  # no identity judgement on turned head
        fail_on_wrong_direction=bool(fail_on_wrong_direction),
    )


def sample_instruction_sequence_research(
    n_steps: int = RESEARCH_C1_N_STEPS,
    *,
    rng=None,
) -> tuple[HeadDirection, ...]:
    """1 or 2 ordered LEFT/RIGHT instructions (UP/DOWN disabled here).

    With 2 steps the second direction differs from the first, so the result is
    (LEFT, RIGHT) or (RIGHT, LEFT) in random order. Does not call production
    ``sample_instruction_sequence`` (which also draws UP/DOWN for
    live_friend_auth).
    """
    n = int(n_steps)
    if n < 1 or n > RESEARCH_C1_MAX_STEPS:
        raise ValueError(f"n_steps must be 1..{RESEARCH_C1_MAX_STEPS} (got {n_steps})")
    r = rng or secrets.SystemRandom()
    first = r.choice(RESEARCH_C1_DIRECTIONS)
    if n == 1:
        return (first,)
    rest = [d for d in RESEARCH_C1_DIRECTIONS if d != first]
    return (first, r.choice(rest))


def sample_single_instruction(
    *,
    rng=None,
) -> tuple[HeadDirection, ...]:
    """Exactly one LEFT/RIGHT instruction (1-step research mode)."""
    return sample_instruction_sequence_research(1, rng=rng)


def fixed_instruction_sequence_research(
    n_steps: int = RESEARCH_C1_N_STEPS,
) -> tuple[HeadDirection, ...]:
    """Deterministic LEFT/RIGHT sequence for the FIXED research condition.

    1 step -> LOOK_LEFT; 2 steps -> LOOK_LEFT then LOOK_RIGHT (order fixed).
    """
    n = int(n_steps)
    if n < 1 or n > RESEARCH_C1_MAX_STEPS:
        raise ValueError(f"n_steps must be 1..{RESEARCH_C1_MAX_STEPS} (got {n_steps})")
    if n == 1:
        return (HeadDirection.LOOK_LEFT,)
    return (HeadDirection.LOOK_LEFT, HeadDirection.LOOK_RIGHT)


def draw_research_challenge1_hud(
    frame: np.ndarray,
    hud: Challenge1HudState,
    *,
    listen_mode: bool = False,
    move_window_s: float | None = None,
    debug: bool = False,
) -> None:
    """Production C1 HUD plus explicit LISTEN / MOVE cues for research."""
    draw_challenge1_hud(frame, hud, debug=debug)
    h, w = frame.shape[:2]
    banner_y = 28
    if listen_mode:
        text = f"LISTEN: {hud.current_instruction or '—'}"
        color = (0, 200, 255)
    elif hud.phase in ("WAIT_MOVE", "HOLD"):
        rem_s = hud.remaining_ms / 1000.0
        total = move_window_s if move_window_s and move_window_s > 0 else None
        if total is not None:
            text = f"MOVE NOW: {hud.current_instruction}  ({rem_s:.1f}s / {total:.0f}s)"
        else:
            text = f"MOVE NOW: {hud.current_instruction}  ({rem_s:.1f}s left)"
        color = (80, 220, 80)
    else:
        text = f"C1 {hud.phase}: {hud.current_instruction or '—'}"
        color = (220, 220, 220)

    cv2.rectangle(frame, (8, h - 56), (min(w - 8, 520), h - 8), (20, 20, 20), -1)
    cv2.putText(
        frame,
        text[:70],
        (18, h - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    # Countdown bar during move window
    if hud.phase in ("WAIT_MOVE", "HOLD") and move_window_s and move_window_s > 0:
        frac = max(0.0, min(1.0, hud.remaining_ms / (move_window_s * 1000.0)))
        bar_x, bar_y, bar_w, bar_h = 18, h - 48, min(480, w - 40), 10
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        fill = int(bar_w * frac)
        if fill > 0:
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + fill, bar_y + bar_h),
                (0, 200, 255),
                -1,
            )


def run_research_challenge1_interactive(
    pipeline: FriendAuthPipeline,
    cap: cv2.VideoCapture,
    *,
    window: str = "VIGIL Research E2E Auth",
    expected_identity: str | None = None,
    timing: ResearchChallenge1Timing | None = None,
    speak: bool = True,
    interrupt_check: Callable[[], bool] | None = None,
    n_steps: int = RESEARCH_C1_N_STEPS,
    rng=None,
    on_prompt: Callable[[int, int, HeadDirection, tuple[HeadDirection, ...]], None]
    | None = None,
    clock: Callable[[], float] = time.perf_counter,
    stop_event: Any | None = None,
    continuity_probe: Any | None = None,
    instructions: tuple[HeadDirection, ...] | None = None,
    binding_session_id: str = "",
    on_step_done: Callable[[dict[str, object]], None] | None = None,
    record_observer: Any | None = None,
    rule_set: C1RuleSetRunConfig | None = None,
) -> ResearchChallenge1Run:
    """
    1- or 2-step ordered Challenge 1 for research E2E.

    Each step gets its own LISTEN prompt (HUD + blocking TTS) and its own move
    window; ``on_prompt(step_index, n_steps, direction)`` fires once per step
    just before the spoken prompt (plus the full planned sequence). Spoken instruction completes before
    WAIT_MOVE. Gesture alone never ACCEPT — parent E2E tool still requires
    fresh frozen PAD + FaceNet after return.
    """
    t_wall0 = clock()
    timing = timing or ResearchChallenge1Timing()
    rs = rule_set
    fail_wrong = True
    if rs is not None:
        from research_rule_sets import B2_STEP_TIMEOUT_MS

        if rs.rules == "baseline" and not rs.shadow:
            timing = replace(timing, step_timeout_ms=B2_STEP_TIMEOUT_MS)
        fail_wrong = not (rs.rules == "baseline" or rs.shadow)
    config = research_challenge1_config(timing, fail_on_wrong_direction=fail_wrong)
    step_results: list[dict[str, object]] = []
    step_started: dict[int, float] = {}
    last_step_i = -1
    if instructions is None:
        instructions = sample_instruction_sequence_research(n_steps, rng=rng)
    else:
        if len(instructions) != int(n_steps):
            raise ValueError(
                f"instructions length {len(instructions)} != n_steps {n_steps}"
            )
    assert len(instructions) == int(n_steps)
    session = Challenge1Session(
        instructions,
        config=config,
        expected_identity=expected_identity,
        clock=clock,
    )
    debug = False
    spoken_for_step = -1
    listen_mode = False
    move_window_s = timing.step_timeout_ms / 1000.0
    inter_step_mode: str | None = None  # "recenter" | "pause"
    inter_step_pause_started: float | None = None
    inter_step_deadline: float | None = None
    inter_step_step_i: int | None = None
    verdict_tracker: Any | None = None
    step_timer_t0: float | None = None

    def _embed_turned(frame: np.ndarray, landmarks: Any) -> Any:
        if rs is None:
            return None
        try:
            from c1_continuity_diag import DIAG_MAX_ABS_YAW

            backend = str(getattr(rs, "identity_backend", "facenet") or "facenet").lower()
            if backend == "arcface" and getattr(rs, "arcface", None) is not None:
                emb, _ms, err = rs.arcface.embed(  # type: ignore[union-attr]
                    frame, landmarks, max_abs_yaw=DIAG_MAX_ABS_YAW
                )
            elif rs.onnx_fwd is not None:
                from research_facenet_scrfd_align import embed_with_scrfd_align

                emb, _a, _ms, err = embed_with_scrfd_align(
                    frame,
                    landmarks,
                    onnx_fwd=rs.onnx_fwd,
                    max_abs_yaw=DIAG_MAX_ABS_YAW,
                )
            else:
                return None
            if emb is None or err:
                return None
            return np.asarray(emb, dtype=np.float64).reshape(-1)
        except Exception:
            return None

    def _fail_from_tracker_reason(reason: str | None) -> None:
        from challenge1_session import Challenge1FailReason

        if not reason or session.done:
            return
        low = reason.lower()
        if "multiple_faces" in low:
            enum = Challenge1FailReason.MULTIPLE_FACES
        elif "face_lost" in low:
            enum = Challenge1FailReason.FACE_LOST
        elif "b2_face_changed" in low:
            enum = Challenge1FailReason.B2_FACE_CHANGED
        elif "plus_face_changed" in low:
            enum = Challenge1FailReason.PLUS_FACE_CHANGED
        else:
            return
        session.phase = Challenge1Phase.FAILED
        session.fail_reason = enum
        session.movement_verified = False

    def _inter_step_active() -> bool:
        return inter_step_mode is not None

    def _needs_inter_step_after_pass() -> bool:
        if session._step_i >= len(instructions) - 1:
            return False
        if timing.step_pause_s <= 0 and not timing.recenter_between_steps:
            return False
        return True

    def _begin_inter_step() -> None:
        nonlocal inter_step_mode, inter_step_pause_started, inter_step_deadline
        nonlocal inter_step_step_i
        inter_step_step_i = session._step_i
        inter_step_pause_started = None
        if timing.recenter_between_steps:
            inter_step_mode = "recenter"
            inter_step_deadline = clock() + timing.recenter_timeout_s
        else:
            inter_step_mode = "pause"
            inter_step_pause_started = clock()

    def _finish_inter_step_and_advance() -> None:
        nonlocal inter_step_mode, inter_step_pause_started, inter_step_deadline
        nonlocal inter_step_step_i, spoken_for_step
        session.advance_after_step_pass()
        spoken_for_step = -1
        inter_step_mode = None
        inter_step_pause_started = None
        inter_step_deadline = None
        inter_step_step_i = None
        print(
            f"[RESEARCH-C1] inter-step pause complete "
            f"({timing.step_pause_s:.1f}s) — next step baseline"
        )

    print(
        f"[RESEARCH-C1] session={session.session_id} "
        f"steps={len(instructions)} "
        f"sequence={'>'.join(d.value for d in instructions)} "
        f"move_timeout_ms={timing.step_timeout_ms:.0f} "
        f"step_pause_s={timing.step_pause_s:.1f} "
        f"recenter_between={timing.recenter_between_steps} "
        f"max_wall_s~{timing.max_wall_s(len(instructions)):.1f} "
        f"blocking_tts={speak}"
    )

    last_cam_seq = 0
    # --webots-preview wraps the reader in PreviewTap: read fresh frames from
    # the underlying LatestFrameReader and still feed the preview.
    base_cap = cap.unwrap() if hasattr(cap, "unwrap") else cap
    reader = base_cap if isinstance(base_cap, LatestFrameReader) else None
    preview_offer = getattr(cap, "offer", None) if base_cap is not cap else None

    def _record_step(
        step_index: int,
        *,
        instruction: HeadDirection,
        outcome: str,
        fail_reason: str,
    ) -> None:
        started = step_started.get(step_index, t_wall0)
        rec = {
            "step_index": int(step_index),
            "instruction": instruction.value,
            "outcome": outcome,
            "fail_reason": fail_reason,
            "duration_ms": round((clock() - started) * 1000.0, 1),
            "binding_session_id": binding_session_id,
        }
        step_results.append(rec)
        if on_step_done is not None:
            try:
                on_step_done(rec)
            except Exception:  # noqa: BLE001
                pass

    while not session.done:
        if interrupt_check and interrupt_check():
            session.cancel()
            break
        if reader is not None:
            ok, frame, cam_seq, is_new = read_fresh_frame(
                reader,
                last_cam_seq,
                interrupt_check=interrupt_check,
                wait=True,
            )
            if not is_new or frame is None:
                if not ok and frame is None:
                    session.observe_detection(
                        face_count=0,
                        landmarks=None,
                        camera_ok=False,
                    )
                continue
            last_cam_seq = cam_seq
            if preview_offer is not None:
                preview_offer(frame)
        else:
            ok, frame, _seq = unpack_camera_read(cap.read())
        if not ok or frame is None:
            session.observe_detection(
                face_count=0,
                landmarks=None,
                camera_ok=False,
            )
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            draw_research_challenge1_hud(
                blank,
                session.hud(),
                listen_mode=listen_mode,
                move_window_s=move_window_s,
                debug=debug,
            )
            cv2.imshow(window, blank)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                session.cancel()
            continue

        t_cap = time.perf_counter()
        det = pipeline.face_detector.detect(frame)
        age_ms = (time.perf_counter() - t_cap) * 1000.0
        lm = None
        yaw_now: float | None = None
        if det.face_count == 1:
            lm = det.faces[0].landmarks
            if lm is not None:
                pose = pose_from_landmarks(np.asarray(lm, dtype=np.float64))
                if pose is not None:
                    yaw_now = float(pose.yaw)
        if continuity_probe is not None:
            # Log-only identity-continuity diagnostics (before HUD draws on frame).
            continuity_probe.observe(
                frame, det, phase=session.phase.value, yaw=yaw_now
            )
        if record_observer is not None:
            from research_recording import observer_call
            observer_call(record_observer, 'detection', det, yaw=yaw_now,
                          pitch=pose.pitch if yaw_now is not None else None)

        if _inter_step_active() and session.phase == Challenge1Phase.PASSED_STEP:
            if inter_step_mode == "recenter":
                centered = yaw_now is not None and abs(yaw_now) <= timing.recenter_max_abs_yaw
                timed_out = (
                    inter_step_deadline is not None and clock() >= inter_step_deadline
                )
                if centered or timed_out:
                    inter_step_mode = "pause"
                    inter_step_pause_started = clock()
                    if timed_out and not centered:
                        print(
                            "[RESEARCH-C1] inter-step recenter timeout — "
                            "continuing after pause"
                        )
            if inter_step_mode == "pause" and inter_step_pause_started is not None:
                if clock() - inter_step_pause_started >= max(0.0, timing.step_pause_s):
                    _finish_inter_step_and_advance()
            draw_research_challenge1_hud(
                frame,
                session.hud(),
                listen_mode=False,
                move_window_s=move_window_s,
                debug=debug,
            )
            if det.face_count == 1:
                f = det.faces[0]
                cv2.rectangle(
                    frame,
                    (int(f.x1), int(f.y1)),
                    (int(f.x2), int(f.y2)),
                    (0, 200, 255),
                    2,
                )
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                session.cancel()
                break
            continue

        phase = session.observe_detection(
            face_count=det.face_count,
            landmarks=lm,
            frame_age_ms=age_ms,
            camera_ok=True,
        )

        if (
            rs is not None
            and verdict_tracker is not None
            and session.phase.value in ("INSTRUCT", "WAIT_MOVE", "HOLD")
        ):
            pose_now = (
                pose_from_landmarks(np.asarray(lm, dtype=np.float64))
                if lm is not None
                else None
            )
            emb_now = (
                _embed_turned(frame, lm)
                if det.face_count == 1 and lm is not None
                else None
            )
            # 12-11 review: step baseline may be locked after the tracker was built;
            # keep the tracker on the session's current step baseline.
            verdict_tracker.set_baseline(session._step.baseline)  # noqa: SLF001
            b2_abort, plus_abort = verdict_tracker.observe(
                phase=session.phase.value,
                face_count=det.face_count,
                pose=pose_now,
                embedding=emb_now,
                face_wh=(
                    (float(det.faces[0].x2 - det.faces[0].x1),
                     float(det.faces[0].y2 - det.faces[0].y1))
                    if det.face_count == 1 and det.faces else None
                ),
            )
            if rs.shadow:
                # 12-13 Seif: shadow records the full turn for offline replay. Same-face
                # change is noted by the tracker and denied at finalize, not aborted live.
                # Shared capture aborts (multiple faces / face lost) still stop the run.
                _fail_from_tracker_reason(
                    _shadow_live_abort_reason(b2_abort or plus_abort)
                )
            elif rs.rules == "baseline":
                _fail_from_tracker_reason(b2_abort)
            else:
                _fail_from_tracker_reason(plus_abort)

        if phase == Challenge1Phase.INSTRUCT and spoken_for_step != session.hud().current_index:
            spoken_for_step = session.hud().current_index
            instr = session.instructions[session.hud().current_index]
            step_started[spoken_for_step] = clock()
            listen_mode = True
            if on_prompt is not None:
                try:
                    on_prompt(
                        spoken_for_step, len(instructions), instr, instructions
                    )
                except Exception as exc:  # noqa: BLE001 - hooks must not break C1
                    print(f"[RESEARCH-C1] on_prompt hook failed: {exc}")
            # Show instruction before speech; do not open move window yet.
            draw_research_challenge1_hud(
                frame,
                session.hud(),
                listen_mode=True,
                move_window_s=move_window_s,
                debug=debug,
            )
            if det.face_count == 1:
                f = det.faces[0]
                cv2.rectangle(
                    frame,
                    (int(f.x1), int(f.y1)),
                    (int(f.x2), int(f.y2)),
                    (0, 200, 255),
                    2,
                )
            cv2.imshow(window, frame)
            cv2.waitKey(1)
            print(f"[RESEARCH-C1] LISTEN -> speaking: {instr.spoken!r}")
            if speak:
                # Blocking: movement window must not start mid-sentence.
                speak_instruction(instr.spoken, blocking=True)
            if timing.post_speech_pause_s > 0:
                import threading

                stop_ev = (
                    stop_event
                    if isinstance(stop_event, threading.Event)
                    else None
                )
                interruptible_sleep(timing.post_speech_pause_s, stop_ev)
            listen_mode = False
            session.on_instruction_spoken()
            step_timer_t0 = clock()
            if rs is not None:
                from research_rule_sets import C1OnlineVerdictTracker, PLUS_SAME_FACE_EVERY_FRAME

                verdict_tracker = C1OnlineVerdictTracker(
                    direction=instr,
                    expected_identity=rs.expected_identity,
                    enrollment_index=rs.enrollment_index,
                    enrollments=rs.enrollments,
                    same_face_enabled=bool(rs.same_face_enabled) and PLUS_SAME_FACE_EVERY_FRAME,
                    shadow=bool(rs.shadow),
                    hold_ms=float(timing.hold_ms),
                    step_timer_t0=step_timer_t0,
                    clock=clock,
                    same_face_max=float(getattr(rs, "same_face_max", 9.0)),
                    distance_metric=str(getattr(rs, "distance_metric", "l2")),
                    gallery_matrices=getattr(rs, "gallery_matrices", None),
                    disabled_rules=frozenset(getattr(rs, "disabled_rules", None) or ()),
                )
                baseline_pose = session._step.baseline  # noqa: SLF001
                verdict_tracker.set_baseline(baseline_pose)
            print(
                f"[RESEARCH-C1] MOVE window open ({move_window_s:.0f}s) "
                f"for {instr.value}"
            )
            continue

        if phase == Challenge1Phase.PASSED_STEP:
            if verdict_tracker is not None:
                verdict_tracker.mark_passed()
            done_i = session._step_i
            if done_i < len(instructions) and not any(
                r.get("step_index") == done_i for r in step_results
            ):
                _record_step(
                    done_i,
                    instruction=instructions[done_i],
                    outcome="pass",
                    fail_reason="NONE",
                )
            if _needs_inter_step_after_pass():
                if not _inter_step_active():
                    _begin_inter_step()
                    print(
                        f"[RESEARCH-C1] step {session._step_i + 1}/{len(instructions)} "
                        f"held — inter-step guard before next prompt"
                    )
            else:
                session.advance_after_step_pass()
                spoken_for_step = -1

        if session.phase == Challenge1Phase.REEVAL and getattr(pipeline, "fasnet", True) is None:
            # Hyp-OC is asynchronous. Gesture is complete; the parent requires
            # recentering and a fresh temporal PAD/identity window before ACCEPT.
            break
        if session.phase == Challenge1Phase.REEVAL:
            # Diagnostic single-frame re-eval only; parent E2E still requires
            # fresh frozen 5s PAD + FaceNet before research ACCEPT.
            result = pipeline.process_verified_frame(frame)
            if record_observer is not None:
                observer_call(record_observer, 'models', dict(detection=result.detection,
                              fasnet=result.fasnet, identity=result.identity))
            policy_ev = evaluate_fasnet_policy(result.fasnet, pipeline.fasnet_policy)
            session.submit_reeval(
                auth_liveness=policy_ev.auth_liveness_state,
                fasnet=result.fasnet,
                identity=result.identity,
                face_count=result.detection.face_count,
                base_outcome=result.outcome,
            )

        draw_research_challenge1_hud(
            frame,
            session.hud(),
            listen_mode=listen_mode,
            move_window_s=move_window_s,
            debug=debug,
        )
        if det.face_count == 1:
            f = det.faces[0]
            cv2.rectangle(
                frame,
                (int(f.x1), int(f.y1)),
                (int(f.x2), int(f.y2)),
                (0, 200, 255),
                2,
            )
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            session.cancel()
            break
        if key in (ord("d"), ord("D")):
            debug = not debug

    result = session.result()
    if session.phase == Challenge1Phase.REEVAL and getattr(pipeline, "fasnet", True) is None:
        from challenge1_session import Challenge1FailReason
        result = replace(result, succeeded_gesture=True,
                         fail_reason=Challenge1FailReason.INSUFFICIENT_EVIDENCE)
    if result.succeeded_gesture:
        for i, instr in enumerate(instructions):
            if not any(r.get("step_index") == i for r in step_results):
                _record_step(
                    i,
                    instruction=instr,
                    outcome="pass",
                    fail_reason="NONE",
                )
    elif not step_results and instructions:
        _record_step(
            0,
            instruction=instructions[0],
            outcome="fail",
            fail_reason=result.fail_reason.value,
        )
    wall_ms = (clock() - t_wall0) * 1000.0
    if continuity_probe is not None:
        print(f"[RESEARCH-C1] {continuity_probe.summary()}")
    print(
        f"[RESEARCH-C1] binding_session={binding_session_id or '-'} "
        f"done gesture_ok={result.succeeded_gesture} "
        f"fail={result.fail_reason.value} "
        f"decision={result.outcome.decision.value if result.outcome else None} "
        f"reason={result.outcome.reason if result.outcome else None}"
    )
    dual_verdict = None
    if rs is not None and verdict_tracker is not None:
        dual_verdict = verdict_tracker.finalize_with_session(
            gesture_ok=bool(result.succeeded_gesture),
            fail_reason=(result.fail_reason.value if result.fail_reason else ""),
        )
        try:
            from research_thesis_rules import evaluate_c1_rule_ablation

            dual_verdict.rule_ablation_c1 = evaluate_c1_rule_ablation(
                verdict_tracker._frames,  # noqa: SLF001
                expected_identity=verdict_tracker._expected,  # noqa: SLF001
                matrices=verdict_tracker._matrices,  # noqa: SLF001
                disabled=frozenset(getattr(rs, "disabled_rules", None) or ()),
                passed_ms=getattr(verdict_tracker, "passed_ms", None),
                plus_first_fail_reason=dual_verdict.plus_first_fail_reason,
            )
        except Exception as exc:  # logging only; never changes a verdict
            print(f"[RULE ABLATION] C1 evaluation failed: {exc!r}", flush=True)
    return ResearchChallenge1Run(
        binding_session_id=binding_session_id,
        result=result,
        step_results=step_results,
        wall_ms=wall_ms,
        dual_verdict=dual_verdict,
    )
