"""LOCAL RESEARCH end-to-end authentication test (camera).

Integrates SCRFD + frozen FasNet 5s median PAD + FaceNet (9.0), C1 and C2 voice.
C2 operating points are uncalibrated; lip alignment does not prove audio origin.

Does NOT change default live_friend_auth behavior, thresholds, models, or enrollment.
Production activation remains off.

Controls:
  Q/ESC — quit
  R     — reset / start a new attempt after ACCEPT/DENY
  D     — toggle debug lines

See RESEARCH_E2E.md.
"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from auth_pipeline import FriendAuthPipeline
from c2_voice import (ASSETS as C2_ASSETS, C2Result, collect_voice_enrollment,
                      pick_challenge_sentence)
from c2_voice_runtime import C2VoiceRuntime
from challenge1_session import Challenge1FailReason
from challenge1_tts import prewarm_tts
from face_bridge import load_face_detector_module
from facenet_identity import (
    DEFAULT_ENROLLMENT_PATH,
    MATCH_THRESHOLD,
    MATCH_THRESHOLD_STATUS,
    FaceNetIdentity,
    build_enrollment_index,
    identity_embedding_count,
    match_identity,
)
from fasnet_decision_policy import active_research_policy
from fasnet_liveness import FasNetClass, FasNetLiveness
from session_camera import is_robot_camera, open_session_camera, require_robot_ip
from live_runtime import (
    InterruptFlag,
    QUIT_KEY_CODES,
    frame_is_usable,
    poll_key_code,
    preview_window_closed,
    run_with_interrupt_guard,
)
from research_e2e_decision import (
    DEFAULT_MAX_POSE_RECENTERS,
    FACENET_UNCERTAIN_GAP,
    IDENTITY_AGG_MEDIAN,
    IDENTITY_AGG_MIN,
    KNOWN_LIMITATION,
    STAGE_STATUS,
    REASON_CASCADE_C1_REQUIRED,
    E2EDecision,
    E2EPhase,
    IdentityState,
    IdentityWindowSummary,
    compare_agg_decisions,
    apply_always_challenge1_route,
    apply_passive_mode_route,
    apply_random_cascade_route,
    enforce_same_identity_after_c1,
    frozen_pad_banner,
    is_unsupported_pose_identity_gap,
    normalize_identity_agg_policy,
    route_after_challenge1,
    route_after_challenge2,
    route_after_pad_window,
    summarize_identity,
)

# BGR (match live_friend_auth left panel)
_GREEN = (40, 200, 40)
_RED = (40, 40, 220)
_AMBER = (0, 180, 255)
_WHITE = (240, 240, 240)
_PANEL = (24, 24, 24)
_BAR_BG = (60, 60, 60)
_BAR_FG = (0, 200, 255)
from challenge1_pose import HeadDirection, pose_from_landmarks
from challenge1_tts import (
    clear_robot_speech_backend,
    laptop_tts_engine_name,
    set_robot_speech_backend,
    set_tts_profiler,
    speak_instruction,
    speak_laptop_only,
)
from research_e2e_challenge1 import (
    RESEARCH_C1_N_STEPS,
    RESEARCH_C1_STEP_TIMEOUT_MS,
    ResearchChallenge1Timing,
    fixed_instruction_sequence_research,
    run_research_challenge1_interactive,
)
from research_post_c1_recenter import (
    DEFAULT_POST_C1_RECENTER_HOLD_S,
    DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW,
    DEFAULT_POST_C1_RECENTER_TIMEOUT_S,
    PostC1RecenterConfig,
    PostC1RecenterTracker,
    RecenterStatus,
)
from research_e2e_pad import (
    FROZEN_PAD_MIN_VALID,
    AUTH_PAD_REAL_MIN,
    FROZEN_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    FROZEN_PAD_WINDOW_S,
    FrozenPadWindowBuffer,
    eval_from_observation,
    utc_now_iso,
)
from research_facenet_diag import (
    FaceNetEvalDiag,
    crop_content_sha256_12,
    diag_to_log_line,
    gallery_low_norm_indices,
    nearest_gallery_hit,
    opencv_extract_diag,
    save_diag_capture,
    suspect_collapsed_embed,
)
from attempt_logger import (
    FINAL_INCOMPLETE,
    AttemptLogger,
    add_cli_args as add_attempt_log_cli_args,
)
from attempt_telemetry import AttemptTelemetry
from session_research_log import (
    REASON_STALE_C1,
    add_session_research_cli_args,
    c1_result_is_stale,
    default_session_logger_from_args,
    make_reset_event,
    new_session_id,
    plan_random_c1_instructions,
)
from research_console import e2e_print
from research_e2e_display import (
    DisplayHangWatchdog,
    HudSnapshot,
    ResearchDisplayLoop,
)
from research_e2e_hud import build_simple_hud_model, draw_simple_hud_panel, hud_mode_display_label
from research_e2e_perf import (
    LatestFrameReader,
    SessionProfiler,
    read_fresh_frame,
    unpack_camera_read,
)
from robot_tts import RobotTtsWorker
from robot_voice import LaptopTtsWorker, RobotVoiceController
from c1_continuity_diag import C1ContinuityProbe

# Max pre-C1 embeddings kept per attempt as C1 continuity reference (diag only).
C1_CONT_REF_MAX = 12
from session_shutdown import (
    ROBOT_STEP_BUDGET_S,
    SessionShutdown,
    destroy_opencv_windows,
    install_crash_trace_logging,
    install_stack_diagnostics,
    opencv_ui_is_closed,
)
from yanshee_http import YansheeHttpClient
from yanshee_neck_center import YansheeNeckCenter
from webots_decision_sender import DEFAULT_PORT as WEBOTS_DEFAULT_PORT
from webots_decision_sender import WebotsDecisionSender
from webots_preview_sender import DEFAULT_PREVIEW_PORT, WebotsPreviewSender
from research_facenet_evidence import (
    evaluate_research_facenet_evidence,
    evaluate_research_facenet_evidence_scrfd,
    match_to_low_norm_gallery_is_invalid,
)
from research_facenet_scrfd_align import reason_is_unsupported_pose
from research_identity_continuity import ContinuityConfig, assess_facenet_continuity
from live_enrollment import (
    DEFAULT_LIVE_ENROLLMENTS_PATH,
    ENROLL_HINT_COOLDOWN_S,
    ENROLL_PHRASE_MOVE_CLOSER,
    face_too_small_for_enroll,
    add_live_enroll_cli_args,
    handle_live_clear_cli,
    load_live_enrollments,
    next_auto_enroll_name,
    resolve_enroll_name,
    run_live_enroll_loop,
)

WINDOW = "VIGIL Research E2E Auth"


def parse_research_auth_mode(
    mode: str,
) -> tuple[str, bool, bool]:
    """Return (auth_mode, c1_always, is_passive).

    Supervisor comparison conditions (webcam):
      passive — passive only (no Challenge 1)
      fixed   — active routing + Challenge 1 every session, fixed LEFT[/RIGHT]
      random  — C1 required before acceptance; remaining uncertainty denies
      random_voice — C1 required before acceptance; C2 if still uncertain
      challenge / active — legacy uncertain-triggered Challenge 1
    """
    m = str(mode or "challenge").strip().lower()
    if m == "active":
        m = "challenge"
    if m == "passive":
        return "passive", False, True
    if m == "fixed":
        return "fixed", True, False
    if m == "random":
        return "random", False, False
    if m == "random_voice":
        return "random_voice", False, False
    return "challenge", False, False


def _plan_c1_instructions_for_attempt(
    attempt: AttemptState,
    *,
    rng: secrets.SystemRandom | None = None,
) -> None:
    """Session-bound instruction plan for fixed/random research modes."""
    if attempt.auth_mode not in ("fixed", "random", "random_voice"):
        attempt.c1_planned_instructions = None
        attempt.c1_plan_session_id = ""
        return
    n = int(attempt.c1_steps)
    if attempt.auth_mode == "fixed":
        attempt.c1_planned_instructions = fixed_instruction_sequence_research(n)
    elif attempt.auth_mode in ("random", "random_voice"):
        attempt.c1_planned_instructions = plan_random_c1_instructions(n, rng=rng)
    else:
        attempt.c1_planned_instructions = None
        attempt.c1_plan_session_id = ""
        return
    attempt.c1_plan_session_id = attempt.session_id


def _init_attempt_session(attempt: AttemptState, *, perf_t: float | None = None) -> None:
    attempt.session_id = new_session_id()
    attempt.session_start_utc = utc_now_iso()
    attempt.session_start_perf = (
        perf_t if perf_t is not None else time.perf_counter()
    )
    attempt.session_reset_events = []
    attempt.c1_step_results = []
    attempt.c1_ms = None
    attempt.c1_issued_session_id = ""
    attempt.challenge_issued_utc = []
    attempt.defer_session_jsonl = False
    attempt.time_to_decision_ms = None
    attempt.session_total_ms = None
    attempt.identity_median_l2 = None
    attempt.c2_fields = {}
    attempt.c2_used_sentence_ids = set()
    attempt.c1_trigger_reasons = []
    attempt.c2_trigger_reasons = []
    attempt.challenge2_status = STAGE_STATUS["challenge2_voice"]


def _mark_session_final_decision(attempt: AttemptState) -> None:
    """Defer session JSONL until reset/shutdown; stamp decision latency from session start."""
    attempt.defer_session_jsonl = True
    if not attempt.final_at_utc:
        attempt.final_at_utc = utc_now_iso()
    if attempt.time_to_decision_ms is None:
        t0 = float(getattr(attempt, "session_start_perf", 0.0) or 0.0)
        if t0 > 0.0:
            attempt.time_to_decision_ms = round(
                (time.perf_counter() - t0) * 1000.0,
                1,
            )


def _flush_session_jsonl(
    attempt: AttemptState,
    *,
    final_decision: str,
    reason: str,
    retries: int = 0,
) -> None:
    logger = attempt.session_logger
    if logger is None:
        return
    try:
        t0 = float(getattr(attempt, "session_start_perf", time.perf_counter()))
        attempt.session_total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ident = attempt.identity
        if ident is not None and ident.median_distance is not None:
            attempt.identity_median_l2 = float(ident.median_distance)
        logger.write_attempt(
            attempt,
            mode=attempt.auth_mode,
            final_decision=final_decision,
            reason=reason,
            retries=int(retries),
            timeouts=int(attempt.timeout_count),
            c1_step_results=attempt.c1_step_results,
        )
        attempt.defer_session_jsonl = False
    except Exception as exc:  # noqa: BLE001
        e2e_print(f"[WARN] session jsonl write failed: {exc}")


def _legacy_gallery_cli_in_argv(argv: list[str]) -> bool:
    return any(
        a == "--enrollment-db" or a.startswith("--enrollment-db=") for a in argv
    )


def _warn_deprecated_gallery_flags(
    *,
    argv: list[str],
    legacy_path: Path,
    live_path: Path,
) -> None:
    if _legacy_gallery_cli_in_argv(argv):
        e2e_print(
            f"[WARN] --enrollment-db was specified ({legacy_path}); the legacy "
            f"photo enrollment gallery is not loaded. Gallery is read only from "
            f"{live_path}."
        )
    if "--live-gallery" in argv:
        e2e_print(
            "[WARN] --live-gallery is ignored; live enrollments are always loaded "
            f"from {live_path} at startup."
        )
    if "--ignore-base-gallery" in argv:
        e2e_print(
            "[WARN] --ignore-base-gallery is ignored; only the live enrollment "
            f"file at {live_path} is used."
        )


def create_scrfd_detector() -> Any:
    """Same SCRFD entry as live_friend_auth: ``FaceDetector()``."""
    return load_face_detector_module().FaceDetector()


# Reject FaceNet queries whose embedding L2-norm is below this floor.
# Gallery min norm in current enrollments is ~4.1; a near-zero query would
# otherwise MATCH under threshold 9.0 (distance ≈ ||gallery||). Research E2E
# only — does not change facenet_identity.py / production matcher.
# NOTE: collapsed DeepFace fallback embeds are ~3.7–4.5 and are NOT blocked
# by this floor (see research_facenet_diag / VIGIL_IMPOSTOR_MEDIAN window #4).
RESEARCH_MIN_QUERY_EMBED_NORM = 2.0

# Research continuity before ACCEPT (not a FaceNet L2 threshold change).
RESEARCH_CONTINUITY = ContinuityConfig(
    min_valid_facenet=5,
    min_trailing_match=3,
    max_tail_age_frames=8,
)


@dataclass
class AttemptState:
    phase: E2EPhase = E2EPhase.COLLECTING_PAD
    last_decision: E2EDecision = E2EDecision.PENDING
    last_reason: str = "starting"
    joint_summary: str = "—"
    pad_state: str = "—"
    pad_median: float | None = None
    pad_n_valid: int = 0
    pad_n_frames_last: int = 0
    window_index: int = 1
    windows_completed: int = 0
    attempt_id: str = field(default_factory=lambda: utc_now_iso())
    identity: IdentityWindowSummary | None = None
    invalid_retries: int = 0
    unsupported_pose_count: int = 0
    other_invalid_count: int = 0
    pose_recenter_count: int = 0
    post_challenge1: bool = False
    expected_identity: str | None = None
    pre_c1_pad_median: float | None = None
    challenge1_note: str = ""
    recenter_note: str = ""
    challenge2_status: str = STAGE_STATUS["challenge2_voice"]
    final_at_utc: str | None = None
    session_t0: float = field(default_factory=time.perf_counter)
    live_fasnet_real: float | None = None
    live_fasnet_spoof: float | None = None
    live_fasnet_class: str | None = None
    frame_seq: int = 0
    last_facenet_frame_seq: int | None = None
    last_facenet_embed_norm: float | None = None
    last_evidence_freshness: str = "missing"
    event_log: list[str] = field(default_factory=list)
    distances_in_window: list[tuple[float, str | None]] = field(default_factory=list)
    # Per-eval diagnostic rows for current window (no embeddings / images).
    facenet_eval_diags: list[dict[str, Any]] = field(default_factory=list)
    # Last valid pre-C1 embeddings of this attempt (in memory only) used as the
    # self-consistency reference for C1 continuity diagnostics.
    c1_reference_embeddings: list[list[float]] = field(default_factory=list)
    identity_agg_policy: str = IDENTITY_AGG_MIN
    auth_mode: str = "challenge"
    c1_always: bool = False
    c1_steps: int = RESEARCH_C1_N_STEPS
    c1_planned_instructions: tuple[HeadDirection, ...] | None = None
    c1_plan_session_id: str = ""
    c1_issued_session_id: str = ""
    challenge_issued_utc: list[str] = field(default_factory=list)
    c1_step_results: list[dict[str, Any]] = field(default_factory=list)
    c1_ms: float | None = None
    c1_trigger_reasons: list[str] = field(default_factory=list)
    c2_trigger_reasons: list[str] = field(default_factory=list)
    c2_used_sentence_ids: set[int] = field(default_factory=set)
    c2_fields: dict[str, Any] = field(default_factory=dict)
    session_id: str = ""
    session_start_utc: str = ""
    session_start_perf: float = 0.0
    session_reset_events: list[dict[str, str]] = field(default_factory=list)
    timeout_count: int = 0
    defer_session_jsonl: bool = False
    time_to_decision_ms: float | None = None
    session_total_ms: float | None = None
    identity_median_l2: float | None = None
    interaction_mode: str = "generic"
    session_logger: Any = field(default=None, repr=False)
    # Optional observer (CSV log + Webots events); never affects decisions.
    telemetry: Any = field(default=None, repr=False)
    # Last FaceNet eval in this window (detect abrupt L2/norm jumps / dup frames).
    _prev_facenet_l2: float | None = None
    _prev_facenet_norm: float | None = None
    _prev_facenet_frame_seq: int | None = None

    def log(self, msg: str, *, console: bool = True) -> None:
        line = f"{utc_now_iso()}  {msg}"
        self.event_log.append(line)
        # Windows cp1252 / Tee-Object must not UnicodeEncodeError mid-session.
        if console:
            e2e_print(f"[E2E] {line}")


def _crop_face(frame_bgr: np.ndarray, face: Any) -> np.ndarray | None:
    x1, y1, x2, y2 = int(face.x1), int(face.y1), int(face.x2), int(face.y2)
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None


def _put(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    color=_WHITE,
    scale: float = 0.48,
    thick: int = 1,
) -> None:
    cv2.putText(
        frame,
        text[:64],
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thick,
        cv2.LINE_AA,
    )


def _draw_progress_bar(
    frame: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    frac: float,
) -> None:
    frac = max(0.0, min(1.0, frac))
    cv2.rectangle(frame, (x, y), (x + width, y + height), _BAR_BG, -1)
    fill = int(width * frac)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + height), _BAR_FG, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), _WHITE, 1)


_LIVE_ENROLL_NAME_MAX_LEN = 48


def _live_enroll_name_char_ok(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch in " _-.")


def _draw_live_enroll_name_popup(
    frame: np.ndarray,
    *,
    name: str,
    error: str = "",
    cursor_on: bool,
) -> None:
    """Modal name entry on the laptop camera window (runner-only; not enrollment HUD)."""
    h, w = frame.shape[:2]
    veil = frame.copy()
    cv2.rectangle(veil, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(veil, 0.55, frame, 0.45, 0, frame)

    panel_w = min(520, max(280, w - 48))
    panel_h = 188
    x0 = (w - panel_w) // 2
    y0 = (h - panel_h) // 2
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), _PANEL, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), _WHITE, 2)

    _put(frame, "Live enrollment - enter name", (x0 + 18, y0 + 32), _WHITE, 0.62, 2)
    field_y0 = y0 + 52
    field_y1 = field_y0 + 40
    cv2.rectangle(frame, (x0 + 16, field_y0), (x0 + panel_w - 16, field_y1), (40, 40, 40), -1)
    cv2.rectangle(frame, (x0 + 16, field_y0), (x0 + panel_w - 16, field_y1), _AMBER, 1)
    shown = name if name else " "
    if cursor_on:
        shown = f"{name}|"
    _put(frame, shown, (x0 + 26, field_y1 - 12), _WHITE, 0.58, 2)

    hint = "Enter = start   Esc = cancel   Backspace = delete"
    _put(frame, hint, (x0 + 18, y0 + panel_h - 52), (180, 180, 180), 0.44, 1)
    if error:
        _put(frame, error, (x0 + 18, y0 + panel_h - 26), _RED, 0.48, 2)


def prompt_live_enroll_name_on_window(
    *,
    cap: Any,
    window: str,
    existing_names: set[str],
    poll_key: Callable[[int], int],
    interrupt_check: Callable[[], bool],
) -> str | None:
    """Block until the operator confirms a live-enroll name or cancels (Esc)."""
    buffer = next_auto_enroll_name(existing_names)
    error = ""
    t0 = time.perf_counter()
    while not interrupt_check():
        if preview_window_closed(window):
            return None
        ok, frame, _seq = unpack_camera_read(cap.read())
        if not ok or frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        display = frame.copy()
        cursor_on = (time.perf_counter() - t0) % 1.0 < 0.5
        _draw_live_enroll_name_popup(
            display, name=buffer, error=error, cursor_on=cursor_on
        )
        cv2.imshow(window, display)
        key = poll_key(20)
        if key == 27:
            return None
        if key in (13, 10):
            name = buffer.strip()
            if not name:
                name = next_auto_enroll_name(existing_names)
            if name in existing_names:
                error = f"Name {name!r} already in gallery"
                continue
            return name
        if key in (8, 127):
            if buffer:
                buffer = buffer[:-1]
            error = ""
            continue
        if key == -1:
            continue
        ch = chr(key)
        if _live_enroll_name_char_ok(ch) and len(buffer) < _LIVE_ENROLL_NAME_MAX_LEN:
            buffer += ch
            error = ""
    return None


def _draw_hud(
    frame: np.ndarray,
    *,
    attempt: AttemptState,
    pad_buf: FrozenPadWindowBuffer,
    perf_now: float,
    face_decision: str,
    face_count: int,
    live_distance: float | None,
    live_recognized: bool | None,
    live_matched_name: str | None,
    camera_state: str,
    debug: bool,
    gallery_empty: bool = False,
) -> None:
    """Left panel: compact by default; full research panel when debug=True (D key)."""
    h, w = frame.shape[:2]
    elapsed_win = pad_buf.elapsed_s(perf_now)
    remain = max(0.0, FROZEN_PAD_WINDOW_S - elapsed_win)
    idn = attempt.identity
    collecting = attempt.phase in (
        E2EPhase.COLLECTING_PAD,
        E2EPhase.COLLECTING_POST_C1_PAD,
        E2EPhase.RETRY,
    )
    running_pad = attempt.pad_state
    if collecting and pad_buf.n_frames() > 0:
        running_pad = pad_buf.decide_current().state
    elif face_count == 0 or face_decision not in ("FACE_OK",):
        running_pad = "—"
    id_state = idn.state.value if idn is not None else None
    id_name = idn.best_identity if idn and idn.best_identity else None
    if not debug:
        model = build_simple_hud_model(
            phase=attempt.phase,
            last_reason=attempt.last_reason,
            auth_mode=attempt.auth_mode,
            pad_elapsed_s=elapsed_win,
            pad_remain_s=remain,
            live_fasnet_real=attempt.live_fasnet_real,
            live_distance=live_distance,
            live_recognized=live_recognized,
            identity_state=id_state,
            matched_name=id_name,
            live_matched_name=live_matched_name,
            face_decision=face_decision,
            face_count=face_count,
            pad_state=running_pad,
            challenge1_note=attempt.challenge1_note,
            gallery_empty=gallery_empty,
        )
        draw_simple_hud_panel(frame, model)
        cam_color = _GREEN if camera_state == "frames_ok" else _AMBER
        _put(
            frame,
            f"Camera: {camera_state.upper()}",
            (max(320, w - 220), 28),
            cam_color,
            0.55,
            2,
        )
        return

    panel_w = min(460, max(320, w // 3))
    x0, y0 = 8, 8
    x1 = x0 + panel_w
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, h - 8), _PANEL, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    def line(text: str, y: int, color=_WHITE, scale=0.48, thick=1) -> int:
        _put(frame, text, (x0 + 10, y), color, scale, thick)
        return y + int(22 * max(0.9, scale / 0.48))

    def section(title: str, y: int) -> int:
        return line(title, y + 4, _WHITE, 0.5, 1)

    frac = (
        min(1.0, elapsed_win / FROZEN_PAD_WINDOW_S)
        if attempt.phase
        in (
            E2EPhase.COLLECTING_PAD,
            E2EPhase.COLLECTING_POST_C1_PAD,
            E2EPhase.RETRY,
        )
        else (1.0 if attempt.pad_state not in ("—",) else 0.0)
    )
    session_s = max(0.0, perf_now - attempt.session_t0)

    if attempt.phase == E2EPhase.ACCEPT:
        title, color = "ACCEPT", _GREEN
    elif attempt.phase in (E2EPhase.DENY, E2EPhase.CHALLENGE2_BLOCKED):
        title, color = attempt.phase.value, _RED
    elif attempt.phase in (
        E2EPhase.AWAITING_CHALLENGE1,
        E2EPhase.CHALLENGE1_RUNNING,
    ):
        title, color = "CHALLENGE 1", _AMBER
    elif attempt.phase in (
        E2EPhase.RECENTERING_POST_C1,
        E2EPhase.RECENTERING_UNSUPPORTED_POSE,
    ):
        title, color = "FACE CAMERA", _AMBER
    else:
        title, color = "EVALUATING", _AMBER

    idn = attempt.identity
    id_state = idn.state.value if idn is not None else "—"
    id_name = (idn.best_identity if idn and idn.best_identity else "—")
    win_l2 = idn.best_distance if idn and idn.best_distance is not None else None

    y = y0 + 32
    y = line("RESEARCH E2E (not production)", y, _AMBER, 0.45, 1)
    y = line(title, y, color, 1.05, 3)
    y = line(f"Phase: {attempt.phase.value}", y, color, 0.5, 1)
    y = line(f"Decision: {attempt.last_decision.value}", y, color, 0.5, 1)
    y = line(f"Reason: {attempt.last_reason}", y, _AMBER, 0.42, 1)
    y = line(f"Mode: {hud_mode_display_label(attempt.auth_mode)}", y, _WHITE, 0.45, 1)
    y = line(f"Joint: {attempt.joint_summary}", y, _WHITE, 0.45, 1)
    if attempt.phase in (
        E2EPhase.RECENTERING_POST_C1,
        E2EPhase.RECENTERING_UNSUPPORTED_POSE,
    ):
        y = line("Return to center — face the camera", y, _AMBER, 0.55, 2)
        y = line(
            attempt.recenter_note or "waiting for frontal pose…",
            y,
            _WHITE,
            0.45,
        )

    y = section("--- PAD (frozen 5s median) ---", y)
    y = line(
        f"Window #{attempt.window_index}  completed={attempt.windows_completed}",
        y,
        _WHITE,
        0.48,
    )
    y = line(
        f"Countdown: {remain:.1f}s / {FROZEN_PAD_WINDOW_S:.0f}s",
        y,
        _AMBER if remain > 0 else _GREEN,
        0.55,
        2,
    )
    _draw_progress_bar(frame, x=x0 + 10, y=y - 8, width=panel_w - 28, height=14, frac=frac)
    y += 22
    y = line(
        f"Obs in window: {pad_buf.n_frames()}  "
        f"valid(last)={attempt.pad_n_valid}/{FROZEN_PAD_MIN_VALID}",
        y,
        _WHITE,
        0.45,
    )
    med = f"{attempt.pad_median:.3f}" if attempt.pad_median is not None else "—"
    y = line(f"Aggregated PAD: {attempt.pad_state}  median_real={med}", y, _WHITE, 0.48)
    live_r = (
        f"{attempt.live_fasnet_real:.3f}"
        if attempt.live_fasnet_real is not None
        else "—"
    )
    y = line(
        f"Live FasNet: class={attempt.live_fasnet_class or '—'}  real={live_r}",
        y,
        _WHITE,
        0.45,
    )
    y = line(
        f"Gates: REAL>={AUTH_PAD_REAL_MIN} SPOOF>={FROZEN_PAD_SPOOF_MIN}",
        y,
        _WHITE,
        0.42,
    )

    y = section("--- FaceNet identity ---", y)
    live_l2 = f"{live_distance:.2f}" if live_distance is not None else "—"
    live_tag = (
        "MATCH"
        if live_recognized
        else ("UNKNOWN" if live_recognized is False else "—")
    )
    y = line(f"Live L2: {live_l2}  ->  {live_tag}", y, _WHITE, 0.5, 1)
    y = line(
        f"Thr: {MATCH_THRESHOLD:.1f} ({MATCH_THRESHOLD_STATUS})  "
        f"agg={attempt.identity_agg_policy}",
        y,
        _WHITE,
        0.42,
    )
    win_l2_s = f"{win_l2:.2f}" if win_l2 is not None else "—"
    med_s = (
        f"{idn.median_distance:.2f}"
        if idn is not None and idn.median_distance is not None
        else "—"
    )
    y = line(
        f"Window ID: {id_state}  min_L2={win_l2_s}  med_L2={med_s}  cand={id_name}",
        y,
        _GREEN if id_state == "MATCH" else (_RED if id_state == "UNKNOWN" else _AMBER),
        0.48,
    )
    if idn is not None:
        y = line(
            f"ID frames: ok={idn.n_facenet_ok} below_thr={idn.n_below_threshold} "
            f"disagree_min_med={idn.min_median_disagreement}",
            y,
            _AMBER if idn.min_median_disagreement else _WHITE,
            0.40,
        )
    y = line(
        f"Evidence: {attempt.last_evidence_freshness}  "
        f"fn_frame=#{attempt.last_facenet_frame_seq}  "
        f"emb_norm={attempt.last_facenet_embed_norm if attempt.last_facenet_embed_norm is not None else '—'}",
        y,
        _WHITE,
        0.40,
    )
    y = line("Identity UNCERTAIN zone: NOT AVAILABLE", y, _AMBER, 0.40)

    y = section("--- Challenges ---", y)
    y = line(
        f"C1: {attempt.challenge1_note or 'idle (1 instruction; only if PAD UNCERTAIN+MATCH)'}",
        y,
        _WHITE,
        0.42,
    )
    y = line(f"C2: {attempt.challenge2_status}", y, _AMBER, 0.42)

    y = section("--- Capture ---", y)
    y = line(f"Faces: {face_count}  {face_decision}  cam={camera_state}", y, _WHITE, 0.45)
    y = line(f"Session elapsed: {session_s:.0f}s", y, _WHITE, 0.45)
    if attempt.final_at_utc:
        y = line(f"Final at: {attempt.final_at_utc}", y, color, 0.40)

    if debug:
        y = section("--- Debug ---", y)
        y = line(KNOWN_LIMITATION[:58] + "…", y, _AMBER, 0.38)
        y = line(FACENET_UNCERTAIN_GAP[:58] + "…", y, _AMBER, 0.38)

    y = line("Q/ESC=quit  R=reset  D=debug", y + 4, _WHITE, 0.42)

    # Top-right camera banner (clear of left panel)
    cam_color = _GREEN if camera_state == "frames_ok" else _AMBER
    _put(frame, f"Camera: {camera_state.upper()}", (max(x1 + 8, w - 220), 28), cam_color, 0.55, 2)


def _open_camera(args: argparse.Namespace) -> Any:
    """Open session camera (webcam index or ``--camera robot``). Tests patch this."""
    return open_session_camera(args)


def _val_decision(decision: E2EDecision | str) -> str:
    return str(getattr(decision, "value", decision))


def _reset_attempt(
    attempt: AttemptState,
    pad_buf: FrozenPadWindowBuffer,
    *,
    reason: str = "key_reset",
) -> None:
    tele = attempt.telemetry
    terminal = attempt.phase in (
        E2EPhase.ACCEPT,
        E2EPhase.DENY,
        E2EPhase.CHALLENGE2_BLOCKED,
    )
    if terminal and reason == "key_reset":
        reason = "decision_done"
    next_session_id = new_session_id()
    if getattr(attempt, "defer_session_jsonl", False):
        evt = make_reset_event(
            reason=reason,
            old_session_id=attempt.session_id,
            new_session_id=next_session_id,
        )
        attempt.session_reset_events.append(evt)
        attempt.log(
            f"SESSION_RESET reason={reason} "
            f"old={evt['old_session_id']} new={evt['new_session_id']}"
        )
        fd = _val_decision(attempt.last_decision)
        _flush_session_jsonl(
            attempt,
            final_decision=fd,
            reason=str(attempt.last_reason or reason),
            retries=int(getattr(tele, "retries", 0) if tele else 0),
        )
    elif not terminal and not attempt.final_at_utc:
        evt = make_reset_event(
            reason=reason,
            old_session_id=attempt.session_id,
            new_session_id=next_session_id,
        )
        attempt.session_reset_events.append(evt)
        attempt.log(
            f"SESSION_RESET reason={reason} "
            f"old={evt['old_session_id']} new={evt['new_session_id']}"
        )
        _flush_session_jsonl(
            attempt,
            final_decision=FINAL_INCOMPLETE,
            reason=f"reset:{reason}",
            retries=int(getattr(tele, "retries", 0) if tele else 0),
        )
    if tele is not None:
        tele.abandon(attempt, reason)  # no-op if the attempt already finished
    attempt.phase = E2EPhase.COLLECTING_PAD
    attempt.last_decision = E2EDecision.PENDING
    attempt.last_reason = "reset"
    attempt.joint_summary = "—"
    attempt.pad_state = "—"
    attempt.pad_median = None
    attempt.pad_n_valid = 0
    attempt.pad_n_frames_last = 0
    attempt.window_index = attempt.windows_completed + 1
    attempt.attempt_id = utc_now_iso()
    attempt.identity = None
    attempt.invalid_retries = 0
    attempt.post_challenge1 = False
    attempt.expected_identity = None
    attempt.pre_c1_pad_median = None
    attempt.challenge1_note = ""
    attempt.recenter_note = ""
    attempt.unsupported_pose_count = 0
    attempt.other_invalid_count = 0
    attempt.pose_recenter_count = 0
    attempt.final_at_utc = None
    attempt.last_facenet_frame_seq = None
    attempt.last_facenet_embed_norm = None
    attempt.last_evidence_freshness = "missing"
    attempt.distances_in_window.clear()
    attempt.facenet_eval_diags.clear()
    attempt.c1_reference_embeddings.clear()
    attempt._prev_facenet_l2 = None
    attempt._prev_facenet_norm = None
    attempt._prev_facenet_frame_seq = None
    attempt.session_id = next_session_id
    attempt.session_start_utc = utc_now_iso()
    attempt.session_start_perf = time.perf_counter()
    attempt.session_reset_events = []
    attempt.c1_step_results = []
    attempt.c1_ms = None
    attempt.c1_issued_session_id = ""
    attempt.challenge_issued_utc = []
    attempt.defer_session_jsonl = False
    attempt.time_to_decision_ms = None
    attempt.timeout_count = 0
    _plan_c1_instructions_for_attempt(attempt)
    if attempt.c1_planned_instructions:
        seq = ">".join(d.value for d in attempt.c1_planned_instructions)
        attempt.log(
            f"C1 session plan session_id={attempt.session_id} "
            f"({attempt.auth_mode}): {seq}"
        )
    pad_buf.reset()
    attempt.log(
        f"attempt reset attempt_id={attempt.attempt_id} "
        f"-> COLLECTING_PAD window=#{attempt.window_index}"
    )
    if tele is not None:
        nc = getattr(attempt, "neck_center", None)
        if nc is not None:
            nc.before_attempt_start(
                attempt,
                telemetry_hold=bool(getattr(tele, "_event_hold", False)),
            )
        tele.start(attempt)


def _note_facenet_continuity(
    attempt: AttemptState,
    *,
    frame_seq: int,
    l2: float,
    emb_norm: float,
) -> None:
    """Research diagnostics for abrupt L2/norm shifts and duplicate evals.

    ``fresh=fresh`` only means this embed was computed from the current crop —
    it does not prove the camera content is temporally independent of a prior
    buffer / virtual-camera cache.
    """
    prev_l2 = attempt._prev_facenet_l2
    prev_norm = attempt._prev_facenet_norm
    prev_seq = attempt._prev_facenet_frame_seq
    if prev_l2 is not None and prev_norm is not None and prev_seq is not None:
        if abs(l2 - prev_l2) < 1e-6 and abs(emb_norm - prev_norm) < 1e-6:
            attempt.log(
                f"FACENET_DUP_EVAL frame=#{frame_seq} prev=#{prev_seq} "
                f"identical_L2={l2:.4f} identical_norm={emb_norm:.3f} "
                f"(possible OpenCV/Camo buffer reuse; fresh!=independent content)",
                console=False,
            )
        else:
            dl2 = l2 - prev_l2
            dnorm = emb_norm - prev_norm
            if abs(dl2) >= 2.0 or abs(dnorm) >= 2.0:
                attempt.log(
                    f"FACENET_JUMP frame=#{frame_seq} prev=#{prev_seq} "
                    f"dL2={dl2:+.3f} dNorm={dnorm:+.3f} "
                    f"L2={prev_l2:.4f}->{l2:.4f} "
                    f"norm={prev_norm:.3f}->{emb_norm:.3f} "
                    f"(fresh flag does not prove camera content continuity)"
                )
    attempt._prev_facenet_l2 = float(l2)
    attempt._prev_facenet_norm = float(emb_norm)
    attempt._prev_facenet_frame_seq = int(frame_seq)


def _apply_pad_route(
    attempt: AttemptState,
    pad_buf: FrozenPadWindowBuffer,
    decision_state: str,
    median_real: float | None,
    n_valid: int,
    n_frames: int,
) -> None:
    policy = normalize_identity_agg_policy(attempt.identity_agg_policy)
    identity = summarize_identity(
        attempt.distances_in_window, agg_policy=policy
    )
    # Continuity gate: block ACCEPT driven by one early MATCH then invalids.
    cont = assess_facenet_continuity(
        attempt.facenet_eval_diags,
        window_end_frame_seq=attempt.frame_seq,
        config=RESEARCH_CONTINUITY,
    )
    if (
        identity.state in (IdentityState.MATCH, IdentityState.UNCERTAIN)
        and not cont.ok
    ):
        attempt.log(
            f"CONTINUITY_GATE reject status={cont.status} reason={cont.reason} "
            f"n_valid={cont.n_valid} trailing_match={cont.n_trailing_match} "
            f"tail_age={cont.tail_age_frames} "
            "(identity forced UNAVAILABLE; thresholds unchanged)"
        )
        identity = IdentityWindowSummary(
            n_facenet_ok=identity.n_facenet_ok,
            best_distance=identity.best_distance,
            median_distance=identity.median_distance,
            max_distance=identity.max_distance,
            n_below_threshold=identity.n_below_threshold,
            recognized=False,
            best_identity=identity.best_identity,
            state=IdentityState.UNAVAILABLE,
            threshold=identity.threshold,
            threshold_status=identity.threshold_status,
            confident_threshold=identity.confident_threshold,
            min_median_disagreement=identity.min_median_disagreement,
            decision_distance=identity.decision_distance,
            agg_policy=identity.agg_policy,
        )
    attempt.identity = identity
    attempt.pad_state = decision_state
    attempt.pad_median = median_real
    attempt.pad_n_valid = n_valid
    attempt.pad_n_frames_last = n_frames
    attempt.windows_completed += 1
    unsupported_pose = is_unsupported_pose_identity_gap(
        n_facenet_ok=identity.n_facenet_ok,
        unsupported_pose_count=attempt.unsupported_pose_count,
        other_invalid_count=attempt.other_invalid_count,
    )
    route = route_after_pad_window(
        pad_state=decision_state,
        identity=identity,
        post_challenge1=attempt.post_challenge1,
        invalid_retry_count=attempt.invalid_retries,
        unsupported_pose=unsupported_pose,
        pose_recenter_count=attempt.pose_recenter_count,
        max_pose_recenters=DEFAULT_MAX_POSE_RECENTERS,
    )
    route_pre_identity_check = route
    route = enforce_same_identity_after_c1(
        route,
        identity=identity,
        expected_identity=attempt.expected_identity,
        post_challenge1=attempt.post_challenge1,
    )
    if route is not route_pre_identity_check:
        attempt.log(
            f"SAME_PERSON_GATE reject expected={attempt.expected_identity} "
            f"post_c1_best={identity.best_identity} -> DENY "
            f"({route.reason}; thresholds unchanged)"
        )
    if attempt.c1_always and attempt.auth_mode not in ("random", "random_voice"):
        route_pre_always = route
        route = apply_always_challenge1_route(
            route, post_challenge1=attempt.post_challenge1
        )
        if route is not route_pre_always:
            attempt.log(
                f"ALWAYS_C1 ({route_pre_always.decision.value}"
                f"->{route.decision.value} reason={route.reason})"
            )
    if attempt.auth_mode == "passive":
        route_pre_passive = route
        route = apply_passive_mode_route(route)
        if route is not route_pre_passive:
            attempt.log(
                f"PASSIVE_MODE binary deny ({route_pre_passive.decision.value}"
                f"->{route.decision.value} reason={route.reason})"
            )
    route = apply_random_cascade_route(
        route, mode=attempt.auth_mode, identity=identity,
        expected_identity=attempt.expected_identity, post_challenge1=attempt.post_challenge1,
    )
    attempt.last_decision = route.decision
    attempt.last_reason = route.reason
    attempt.phase = route.phase
    attempt.joint_summary = route.joint_summary
    cmp = compare_agg_decisions(attempt.distances_in_window)
    attempt.log(
        f"window#{attempt.window_index} attempt_id={attempt.attempt_id} "
        f"PAD={decision_state} median_real={median_real} "
        f"n_valid={n_valid}/{n_frames} id={identity.state.value} "
        f"agg={policy} decision_L2={identity.decision_distance} "
        f"min_L2={identity.best_distance} med_L2={identity.median_distance} "
        f"max_L2={identity.max_distance} below_thr={identity.n_below_threshold}/"
        f"{identity.n_facenet_ok} disagree={identity.min_median_disagreement} "
        f"cand={identity.best_identity} freshness={attempt.last_evidence_freshness} "
        f"last_fn_frame=#{attempt.last_facenet_frame_seq} "
        f"pose_gap={unsupported_pose} "
        f"pose_inv={attempt.unsupported_pose_count}/"
        f"other_inv={attempt.other_invalid_count} "
        f"pose_recenter={attempt.pose_recenter_count}/{DEFAULT_MAX_POSE_RECENTERS} "
        f"-> {route.decision.value} ({route.reason})"
    )
    attempt.log(
        f"AGG_COMPARE window=#{attempt.window_index} "
        f"min->{cmp['min']['state']}@{cmp['min']['decision_distance']} "
        f"median->{cmp['median']['state']}@{cmp['median']['decision_distance']} "
        f"differ={cmp['decisions_differ']}"
    )
    if identity.min_median_disagreement:
        if policy == IDENTITY_AGG_MIN:
            attempt.log(
                "WARN identity_min_median_disagreement: window MATCH driven by "
                "min L2 while median L2 is above threshold - intermittent "
                "collision or non-independent frames suspected "
                "(active agg=min; pass --facenet-window-agg median to experiment)"
            )
        else:
            attempt.log(
                "INFO identity_min_median_disagreement: min would MATCH but "
                "active agg=median -> UNKNOWN/DENY path under thr 9.0"
            )
    if route.decision == E2EDecision.ACCEPT:
        age_frames = (
            None
            if attempt.last_facenet_frame_seq is None
            else attempt.frame_seq - attempt.last_facenet_frame_seq
        )
        attempt.log(
            f"ACCEPT_DIAG attempt_id={attempt.attempt_id} "
            f"matched_id={identity.best_identity} agg={policy} "
            f"decision_L2={identity.decision_distance} "
            f"min_L2={identity.best_distance} "
            f"med_L2={identity.median_distance} n_below={identity.n_below_threshold}/"
            f"{identity.n_facenet_ok} evidence={attempt.last_evidence_freshness} "
            f"facenet_frame_age={age_frames} "
            f"per_eval_L2={[round(d['l2'], 3) for d in attempt.facenet_eval_diags[-12:]]}"
        )
    if route.phase == E2EPhase.RECENTERING_UNSUPPORTED_POSE:
        # Fresh evidence only after FACE CAMERA — never inherit prior MATCH/L2.
        attempt.pose_recenter_count += 1
        attempt.distances_in_window.clear()
        attempt.facenet_eval_diags.clear()
        attempt.unsupported_pose_count = 0
        attempt.other_invalid_count = 0
        attempt.identity = None
        attempt.last_facenet_frame_seq = None
        attempt.last_facenet_embed_norm = None
        attempt.last_evidence_freshness = "missing"
        attempt._prev_facenet_l2 = None
        attempt._prev_facenet_norm = None
        attempt._prev_facenet_frame_seq = None
        pad_buf.reset()
        attempt.last_decision = E2EDecision.PENDING
        attempt.log(
            f"UNSUPPORTED_POSE recenter #{attempt.pose_recenter_count}/"
            f"{DEFAULT_MAX_POSE_RECENTERS} — FACE CAMERA; prior identity "
            "evidence cleared (no auto-ACCEPT; continuity still required)"
        )
    elif route.decision == E2EDecision.RETRY:
        attempt.invalid_retries += 1
        attempt.distances_in_window.clear()
        attempt.facenet_eval_diags.clear()
        attempt.unsupported_pose_count = 0
        attempt.other_invalid_count = 0
        attempt._prev_facenet_l2 = None
        attempt._prev_facenet_norm = None
        attempt._prev_facenet_frame_seq = None
        pad_buf.reset()
        attempt.window_index = attempt.windows_completed + 1
        attempt.phase = (
            E2EPhase.COLLECTING_POST_C1_PAD
            if attempt.post_challenge1
            else E2EPhase.COLLECTING_PAD
        )
        attempt.last_decision = E2EDecision.PENDING
        attempt.last_reason = route.reason
    elif route.decision in (
        E2EDecision.ACCEPT,
        E2EDecision.DENY,
        E2EDecision.CHALLENGE2_UNAVAILABLE,
    ):
        _mark_session_final_decision(attempt)
        attempt.distances_in_window.clear()
        attempt.facenet_eval_diags.clear()
        attempt._prev_facenet_l2 = None
        attempt._prev_facenet_norm = None
        attempt._prev_facenet_frame_seq = None
        pad_buf.reset()
    elif route.decision == E2EDecision.CHALLENGE1_REQUIRED:
        attempt.c1_trigger_reasons = (["pad_uncertain"] if decision_state == "UNCERTAIN" else []) + (
            ["identity_uncertain"] if identity.state == IdentityState.UNCERTAIN else [])
        if route.reason == REASON_CASCADE_C1_REQUIRED:
            attempt.c1_trigger_reasons.append(route.reason)
        attempt.expected_identity = identity.best_identity
        attempt.pre_c1_pad_median = median_real
        attempt.distances_in_window.clear()
        attempt.facenet_eval_diags.clear()
        attempt._prev_facenet_l2 = None
        attempt._prev_facenet_norm = None
        attempt._prev_facenet_frame_seq = None
        pad_buf.reset()
        attempt.window_index = attempt.windows_completed + 1
    elif route.decision == E2EDecision.CHALLENGE2_REQUIRED:
        attempt.c2_trigger_reasons = (["pad_uncertain"] if decision_state == "UNCERTAIN" else []) + (
            ["identity_uncertain"] if identity.state == IdentityState.UNCERTAIN else [])
        pad_buf.reset()
    if attempt.telemetry is not None:
        attempt.telemetry.on_route(attempt, route)


def _finish_c2_attempt(attempt: AttemptState, result: C2Result) -> None:
    attempt.c2_fields = result.log_fields()
    unavailable = result.fail_reason in ('no_voice_enrollment', 'models_unavailable', 'tts_unavailable')
    route = route_after_challenge2(passed=result.passed, fail_reason=result.fail_reason, unavailable=unavailable)
    attempt.challenge2_status = 'CHALLENGE2_UNAVAILABLE' if unavailable else 'IMPLEMENTED'
    attempt.c2_fields['c2_availability'] = attempt.challenge2_status
    attempt.phase = route.phase
    # Preserve the unavailable placeholder/status, but record the auth result as DENY.
    attempt.last_decision = E2EDecision.DENY if unavailable else route.decision
    attempt.last_reason = route.reason
    _mark_session_final_decision(attempt)
    attempt.log(f"C2 decision={attempt.last_decision.value} reason={route.reason} "
                f"WER={result.wer} speaker={result.speaker_score} lip={result.lipsync_score} "
                f"error={result.error}")
    if attempt.telemetry is not None:
        attempt.telemetry.on_challenge2_result(attempt, result)


EXIT_USER_QUIT = 10


def run_session(
    args: argparse.Namespace,
    interrupt: InterruptFlag,
    shutdown: SessionShutdown | None = None,
) -> int:
    shutdown = shutdown or SessionShutdown(interrupt)
    setattr(args, "_session_stop", shutdown.stop_event)
    use_display_thread = bool(getattr(args, "display_thread", False))
    console_handler_on = not bool(getattr(args, "no_console_handler", False))
    print(
        f"[INFO] Session flags: console_handler={'on' if console_handler_on else 'off'} "
        f"display_thread={'on' if use_display_thread else 'off'}",
        file=sys.stderr,
    )
    identity_agg = normalize_identity_agg_policy(
        getattr(args, "facenet_window_agg", IDENTITY_AGG_MIN)
    )
    run_mode_raw = str(getattr(args, "mode", "challenge"))
    run_mode, c1_always, passive_mode = parse_research_auth_mode(run_mode_raw)
    banner = frozen_pad_banner(identity_agg_policy=identity_agg)
    e2e_print("[INFO] VIGIL LOCAL RESEARCH E2E - production_activation=False")
    e2e_print(f"[INFO] stages={banner['stages']}")
    e2e_print(
        f"[INFO] frozen PAD: {FROZEN_PAD_WINDOW_S}s median auth REAL>={AUTH_PAD_REAL_MIN} "
        f"(enrollment per-frame REAL>={FROZEN_PAD_REAL_MIN}) "
        f"SPOOF>={FROZEN_PAD_SPOOF_MIN} min_valid={FROZEN_PAD_MIN_VALID}"
    )
    e2e_print(f"[INFO] FaceNet threshold={MATCH_THRESHOLD} ({MATCH_THRESHOLD_STATUS})")
    e2e_print(
        f"[INFO] FaceNet window aggregation={identity_agg} "
        f"({banner['identity_window_agg_note']})"
    )
    if identity_agg == IDENTITY_AGG_MEDIAN:
        e2e_print(
            "[INFO] EXPERIMENTAL: median(L2) zones MATCH<6.0 / UNCERTAIN<9.0 "
            "(per-frame gallery NN unchanged; threshold still UNVALIDATED)"
        )
    e2e_print(f"[WARN] {KNOWN_LIMITATION}")
    e2e_print(f"[WARN] {FACENET_UNCERTAIN_GAP}")
    e2e_print("[INFO] Challenge 2 voice: implemented for random_voice; operating points not calibrated")
    if passive_mode:
        e2e_print(
            "[INFO] mode=passive: binary ACCEPT only on PAD=REAL + identity=MATCH "
            "(continuity unchanged); all other outcomes DENY (no Challenge 1)"
        )
    elif run_mode == "fixed":
        e2e_print(
            "[INFO] mode=fixed: Challenge 1 on EVERY session after first PAD "
            "window (including REAL+MATCH); fixed LOOK_LEFT"
            + (
                " then LOOK_RIGHT when --c1-steps 2"
                if int(getattr(args, "c1_steps", RESEARCH_C1_N_STEPS)) == 2
                else ""
            )
        )
    elif run_mode in ("random", "random_voice"):
        e2e_print(
            f"[INFO] mode={run_mode}: session-bound random C1 is required before acceptance"
        )
    else:
        e2e_print(
            "[INFO] Challenge 1 when PAD=UNCERTAIN or FaceNet=UNCERTAIN "
            "(6.0<=L2<9.0); never on PAD=REAL + FaceNet=MATCH (L2<6.0)"
        )
    recenter_enabled = not bool(getattr(args, "no_post_c1_recenter", False))
    recenter_cfg = PostC1RecenterConfig(
        max_abs_yaw=float(
            getattr(args, "post_c1_recenter_max_abs_yaw", DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW)
        ),
        hold_s=float(
            getattr(args, "post_c1_recenter_hold_s", DEFAULT_POST_C1_RECENTER_HOLD_S)
        ),
        timeout_s=float(
            getattr(
                args, "post_c1_recenter_timeout_s", DEFAULT_POST_C1_RECENTER_TIMEOUT_S
            )
        ),
    )
    if recenter_enabled:
        e2e_print(
            "[INFO] Post-C1 recenter ON "
            f"(max_abs_yaw={recenter_cfg.max_abs_yaw} "
            f"hold_s={recenter_cfg.hold_s} timeout_s={recenter_cfg.timeout_s}; "
            "pose reacquire only — FaceNet/PAD thresholds unchanged)"
        )
    else:
        e2e_print(
            "[WARN] Post-C1 recenter OFF — immediate fresh PAD after gesture "
            "(known DeepFace profile-crop failure mode)"
        )
    facenet_preprocess = str(
        getattr(args, "facenet_preprocess", "opencv")
    ).strip().lower()
    e2e_print(
        f"[INFO] FaceNet preprocess={facenet_preprocess} "
        f"(continuity min_valid={RESEARCH_CONTINUITY.min_valid_facenet} "
        f"trailing_match={RESEARCH_CONTINUITY.min_trailing_match} "
        f"max_tail_age_frames={RESEARCH_CONTINUITY.max_tail_age_frames})"
    )
    if facenet_preprocess == "scrfd_align":
        e2e_print(
            "[INFO] scrfd_align preprocess (default); live enrollments use the same "
            "SCRFD warp pipeline."
        )

    legacy_enroll_path = Path(args.enrollment_db)
    live_path = Path(
        getattr(args, "live_enrollments_path", None) or DEFAULT_LIVE_ENROLLMENTS_PATH
    )
    _warn_deprecated_gallery_flags(
        argv=sys.argv,
        legacy_path=legacy_enroll_path,
        live_path=live_path,
    )
    db = load_live_enrollments(live_path)
    identities = db.get("identities") or {}
    n_ids = len(identities)
    n_emb = sum(identity_embedding_count(db, i) for i in identities)
    gallery_empty = n_emb <= 0
    if gallery_empty:
        e2e_print(
            "[INFO] Empty live gallery; identities UNKNOWN until you press E to enroll."
        )
    print(
        f"[INFO] Live enrollment gallery path={live_path} "
        f"identities={n_ids} embeddings={n_emb} "
        f"ids={list(identities.keys())}"
    )

    detector = create_scrfd_detector()
    # Pipeline used for Challenge 1 interactive re-eval (single-frame diagnostic).
    # Final ACCEPT is gated by frozen temporal PAD in this tool, not C1's ACCEPT.
    pipeline = FriendAuthPipeline(
        detector,
        enrollment_path=live_path,
        match_threshold=MATCH_THRESHOLD,
        fasnet_policy=active_research_policy(),
    )
    print("[INFO] Warming FasNet + FaceNet...")
    pipeline.warm_up()
    robot_voice: RobotVoiceController | None = None
    robot_vol_restore: int | None = None
    robot_http: YansheeHttpClient | None = None
    profiler = SessionProfiler(enabled=bool(getattr(args, "profile", False)))
    if profiler.enabled:
        e2e_print("[INFO] Session profiler enabled (--profile); summary at exit")
        set_tts_profiler(
            lambda start_ms, total_ms: profiler.note_tts_phrase(
                start_ms=start_ms, total_ms=total_ms
            )
        )

    use_robot_voice = bool(getattr(args, "robot_voice", False)) and not args.no_tts
    if use_robot_voice:
        ip = require_robot_ip(args, context="--robot-voice")
        robot_http = YansheeHttpClient(ip)

        def _profiler_cm(name: str) -> Any:
            return profiler.stage(name)

        def _laptop_fallback(text: str, blocking: bool) -> None:
            speak_laptop_only(text, blocking=blocking)

        worker = RobotTtsWorker(
            ip,
            laptop_fallback=_laptop_fallback,
            allow_laptop_fallback=not bool(getattr(args, "no_laptop_fallback", False)),
            profiler_stage=_profiler_cm if profiler.enabled else None,
            stop_event=shutdown.stop_event,
        )
        worker.startup()
        robot_voice = RobotVoiceController(
            worker,
            detail=str(getattr(args, "robot_voice_detail", "minimal")),
        )
        robot_voice.set_gallery_empty(gallery_empty)
        vol = getattr(args, "robot_volume", None)
        if vol is not None:
            robot_vol_restore = robot_http.get_volume()
            robot_http.set_volume(int(vol))
            e2e_print(f"[INFO] Robot volume set to {int(vol)}")
    elif is_robot_camera(getattr(args, "camera", 0)):
        require_robot_ip(args, context="--camera robot")

    # Decision / attempt phrases: robot controller when --robot-voice, else the
    # same controller over laptop TTS so webcam mode mirrors the robot.
    decision_voice: RobotVoiceController | None = robot_voice
    if decision_voice is None and not args.no_tts:
        decision_voice = RobotVoiceController(
            LaptopTtsWorker(),
            detail=str(getattr(args, "robot_voice_detail", "minimal")),
        )
        decision_voice.set_gallery_empty(gallery_empty)

    prewarm_tts(background=False)
    if profiler.enabled and not use_robot_voice and not args.no_tts:
        e2e_print(f"[INFO] Laptop TTS engine={laptop_tts_engine_name()}")
    pipeline._enrollments = db
    pipeline._enrollment_index = build_enrollment_index(db)
    fasnet: FasNetLiveness = pipeline.fasnet
    facenet: FaceNetIdentity = pipeline.facenet
    print(
        f"[INFO] FaceNet backend={facenet.backend} "
        f"gallery identities={n_ids} embeddings={n_emb} "
        f"research_min_query_embed_norm={RESEARCH_MIN_QUERY_EMBED_NORM}"
    )
    for ident_id in identities:
        low = gallery_low_norm_indices(
            pipeline.enrollment_index, identity_id=ident_id, norm_max=6.0
        )
        if low:
            print(
                f"[WARN] Gallery identity={ident_id} has {len(low)} low-norm "
                f"(<6.0) embeddings at indices {[i for i, _ in low]} "
                f"(norms={[round(n, 3) for _, n in low]}). "
                f"Collapsed DeepFace fallback queries can MATCH these under thr 9.0."
            )

    diag_capture_dir: Path | None = getattr(args, "facenet_diag_capture_dir", None)
    diag_capture_mode = getattr(args, "facenet_diag_capture_mode", "suspect")
    diag_opencv_always = bool(getattr(args, "facenet_diag_opencv", False))
    if diag_capture_dir is not None:
        print(
            f"[INFO] FaceNet diag capture dir={diag_capture_dir} "
            f"mode={diag_capture_mode} (C=force capture once)"
        )

    pad_buf = FrozenPadWindowBuffer()
    attempt = AttemptState(identity_agg_policy=identity_agg)
    attempt.c1_always = c1_always
    attempt.c1_steps = int(getattr(args, "c1_steps", RESEARCH_C1_N_STEPS))
    attempt.interaction_mode = str(getattr(args, "interaction_mode", "generic") or "generic")
    attempt.session_logger = default_session_logger_from_args(args)
    _init_attempt_session(attempt)
    attempt.neck_center = YansheeNeckCenter.maybe_create(args)
    if robot_voice is not None:
        set_robot_speech_backend(
            lambda text, blocking=False: robot_voice.user_speak(
                text, blocking=blocking, attempt_id=attempt.attempt_id,
            ),
            mute_laptop=True,
        )
    log_dir = getattr(args, "attempt_log_dir", None)  # None -> no CSV (tests)
    sender = WebotsDecisionSender(
        getattr(args, "webots_host", None),
        int(getattr(args, "webots_port", WEBOTS_DEFAULT_PORT)),
    )
    tele = AttemptTelemetry(
        mode=run_mode,
        c1_steps=(
            None
            if run_mode == "passive"
            else int(getattr(args, "c1_steps", RESEARCH_C1_N_STEPS))
        ),
        label=str(getattr(args, "label", "") or ""),
        sender=sender,
        logger=AttemptLogger(log_dir) if log_dir is not None else None,
        voice=decision_voice,
    )
    attempt.auth_mode = run_mode
    attempt.telemetry = tele
    voice_runtime = C2VoiceRuntime(
        assets=Path(getattr(args, "c2_assets", C2_ASSETS)),
        device=str(getattr(args, "c2_device", "auto")),
        model_name=str(getattr(args, "c2_asr_model", "small.en")),
        mic=getattr(args, "c2_mic", None), speak=not args.no_tts,
    )
    _plan_c1_instructions_for_attempt(attempt)
    attempt.log(
        f"session start session_id={attempt.session_id} "
        f"interaction_mode={attempt.interaction_mode}"
    )
    if sender.enabled:
        attempt.log(
            f"webots sender -> {sender.host}:{sender.port} (non-blocking, drop on failure)"
        )
    capture_once = False
    post_c1_recenter: PostC1RecenterTracker | None = None

    cap = _open_camera(args)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:  # noqa: BLE001
        pass
    cap = LatestFrameReader(
        cap,
        profiler=profiler if profiler.enabled else None,
        stop_event=shutdown.stop_event,
    )
    # Best-effort backend label for Camo / MSMF / DSHOW debugging.
    backend_name = type(cap).__name__
    try:
        api = int(cap.get(cv2.CAP_PROP_BACKEND))
        backend_name = f"{backend_name}/api={api}"
    except Exception:  # noqa: BLE001
        pass
    cam_label = (
        f"robot ip={getattr(args, 'robot_ip', '')}"
        if is_robot_camera(getattr(args, "camera", 0))
        else f"index={args.camera}"
    )
    print(f"[INFO] Camera opened {cam_label} capture={backend_name}")
    neck_center: YansheeNeckCenter | None = getattr(attempt, "neck_center", None)
    if neck_center is not None:
        neck_center._stop_event = shutdown.stop_event
        neck_center.before_attempt_start(attempt, telemetry_hold=False)
    tele.start(attempt)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    preview = None  # optional robot-display preview (off by default)
    if getattr(args, "webots_preview", False):
        preview = WebotsPreviewSender(
            getattr(args, "webots_host", None) or "127.0.0.1",
            int(getattr(args, "webots_preview_port", DEFAULT_PREVIEW_PORT)),
        )
        cap = preview.wrap(cap)
        attempt.log(
            f"webots preview -> {preview.host}:{preview.port} (~5 fps, drop on failure)"
        )
    display_loop: ResearchDisplayLoop | None = None
    display_watchdog: DisplayHangWatchdog | None = None

    def _handle_session_key(key: int) -> None:
        nonlocal debug, capture_once
        if shutdown.key_requests_quit(key):
            return
        if key in (ord("r"), ord("R")):
            _reset_attempt(attempt, pad_buf)
        if key in (ord("d"), ord("D")):
            debug = not debug
        if key in (ord("c"), ord("C")):
            capture_once = True
            attempt.log("diag capture armed (next FaceNet eval)")
        _try_live_enroll_key(key)

    def _publish_hud(
        *,
        frame_ok: bool,
        perf_now: float | None = None,
        frame: np.ndarray | None = None,
    ) -> None:
        snap = HudSnapshot(
            attempt=attempt,
            pad_buf=pad_buf,
            perf_now=perf_now if perf_now is not None else time.perf_counter(),
            face_decision=face_decision,
            face_count=face_count,
            live_distance=live_distance,
            live_recognized=live_recognized,
            live_matched_name=live_matched_name,
            box_xyxy=box_xyxy,
            camera_state=camera_state if frame_ok else "waiting_for_frames",
            debug=debug,
        )
        if display_loop is not None:
            display_loop.publish(snap)
            return
        if opencv_ui_is_closed():
            return
        if not frame_ok or frame is None:
            display = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            display = frame.copy()
            if snap.box_xyxy is not None:
                x1, y1, x2, y2 = snap.box_xyxy
                color = (80, 220, 80) if snap.live_recognized else (80, 80, 240)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        _draw_hud_for_display(
            display,
            attempt=snap.attempt,
            pad_buf=snap.pad_buf,
            perf_now=snap.perf_now,
            face_decision=snap.face_decision,
            face_count=snap.face_count,
            live_distance=snap.live_distance,
            live_recognized=snap.live_recognized,
            live_matched_name=snap.live_matched_name,
            camera_state=snap.camera_state,
            debug=snap.debug,
        )
        cv2.imshow(WINDOW, display)
        profiler.note_display_frame()
        key = poll_key_code(1)
        if key != -1:
            _handle_session_key(key)
        if shutdown.window_closed_requests_quit(WINDOW, preview_window_closed(WINDOW)):
            return

    def _on_display_frame() -> None:
        profiler.note_display_frame()

    def _draw_hud_for_display(frame: np.ndarray, **kwargs: Any) -> None:
        _draw_hud(frame, gallery_empty=gallery_empty, **kwargs)

    if use_display_thread:
        display_watchdog = DisplayHangWatchdog()
        display_watchdog.start()
        display_loop = ResearchDisplayLoop(
            cap=cap,
            window=WINDOW,
            draw_hud_fn=_draw_hud_for_display,
            poll_key_fn=poll_key_code,
            on_key=_handle_session_key,
            preview_closed_fn=preview_window_closed,
            on_frame_shown=_on_display_frame,
            stop_event=shutdown.stop_event,
            hang_watchdog=display_watchdog,
        )
        display_loop.start()

    def _register_shutdown_cleanups() -> None:
        def _flush_telemetry() -> None:
            if getattr(attempt, "defer_session_jsonl", False):
                _flush_session_jsonl(
                    attempt,
                    final_decision=_val_decision(attempt.last_decision),
                    reason=str(attempt.last_reason or "session_end"),
                    retries=int(getattr(tele, "retries", 0)),
                )
            tele.ensure_finished(attempt)
            tele.abandon(attempt, "session_end")

        shutdown.register("telemetry", _flush_telemetry)
        shutdown.register("webots_sender", sender.close)
        if preview is not None:
            shutdown.register("webots_preview", preview.close)

        def _release_camera() -> None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

        shutdown.register("camera", _release_camera)

        def _stop_display() -> None:
            if display_loop is not None:
                display_loop.stop()

        shutdown.register("display_loop", _stop_display)
        shutdown.register("opencv_windows", destroy_opencv_windows)

        def _robot_voice() -> None:
            if robot_voice is not None:
                robot_voice.shutdown()
            clear_robot_speech_backend()

        shutdown.register("robot_voice", _robot_voice)

        def _robot_volume() -> None:
            if robot_http is not None and robot_vol_restore is not None:
                robot_http.set_volume(robot_vol_restore)

        shutdown.register("robot_volume", _robot_volume)

    _register_shutdown_cleanups()
    last_eval_t = 0.0
    last_camera_seq = 0
    # 0 = evaluate every usable preview frame (tests / high-rate research).
    eval_interval_s = max(0.0, float(args.min_interval_ms) / 1000.0)
    debug = False
    face_decision = "NO_FACE"
    face_count = 0
    live_distance: float | None = None
    live_recognized: bool | None = None
    live_matched_name: str | None = None
    box_xyxy: tuple[int, int, int, int] | None = None
    camera_state = "frames_ok"

    def _try_live_enroll_key(key: int) -> None:
        nonlocal gallery_empty
        if key not in (ord("e"), ord("E")):
            return
        existing = set((pipeline.enrollments.get("identities") or {}).keys())
        cli_name = (getattr(args, "enroll_name", "") or "").strip()
        if display_loop is not None:
            display_loop.suspend()
        try:
            if cli_name:
                name = resolve_enroll_name(cli_name, existing)
            else:
                name = prompt_live_enroll_name_on_window(
                    cap=cap,
                    window=WINDOW,
                    existing_names=existing,
                    poll_key=poll_key_code,
                    interrupt_check=shutdown.stop_event.is_set,
                )
            if not name:
                return
            if robot_voice is not None:
                robot_voice.set_enroll_identity(name)
            enroll_speak = (
                (
                    lambda text, blocking=True: robot_voice.user_speak(  # type: ignore[union-attr]
                        text, blocking=blocking, attempt_id=attempt.attempt_id
                    )
                )
                if robot_voice is not None
                else speak_instruction
            )

            def enroll_voice(session):
                voice_gallery = {"identities": dict(pipeline.enrollments.get("identities") or {})}
                voice_gallery["identities"][name] = {"embeddings": session.embeddings}
                voice_index = build_enrollment_index(voice_gallery)
                return collect_voice_enrollment(name, lambda sentence, enrollment: voice_runtime.run_utterance(
                    sentence, expected_user=name, gallery=voice_gallery, enrollment_index=voice_index,
                    cap=cap, window=WINDOW, detector=detector, fasnet=fasnet, facenet=facenet,
                    poll_key=poll_key_code, stop_check=shutdown.stop_event.is_set,
                    preprocess=facenet_preprocess, min_query_embed_norm=RESEARCH_MIN_QUERY_EMBED_NORM,
                    enrollment=enrollment,
                ))

            ok_enroll, msg = run_live_enroll_loop(
                cap=cap,
                window=WINDOW,
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity=name,
                live_path=live_path,
                poll_key=poll_key_code,
                interrupt_check=shutdown.stop_event.is_set,
                min_interval_s=eval_interval_s,
                on_hold_telemetry=(
                    (lambda: tele.hold_events()) if tele is not None else None
                ),
                on_release_telemetry=(
                    (lambda: tele.release_events()) if tele is not None else None
                ),
                on_enroll_start=(
                    (lambda: tele.on_enroll_start(attempt, identity=name))
                    if tele is not None
                    else None
                ),
                on_enroll_progress=(
                    (lambda c, t, h: tele.on_enroll_progress(attempt, c, t, h))
                    if tele is not None
                    else None
                ),
                on_enroll_end=(
                    (lambda ok, reason: tele.on_enroll_end(attempt, ok=ok, reason=reason))
                    if tele is not None
                    else None
                ),
                enroll_debug=bool(getattr(args, "enroll_debug", False)),
                speak_fn=enroll_speak,
                profiler=profiler if profiler.enabled else None,
                turn_phases=(run_mode != "passive"),
                voice_enroll=enroll_voice,
            )
        finally:
            if display_loop is not None:
                display_loop.resume()
        attempt.log(f"live_enroll {name}: {msg}")
        if ok_enroll:
            live_db = load_live_enrollments(live_path)
            pipeline._enrollments = live_db
            pipeline._enrollment_index = build_enrollment_index(live_db)
            db = live_db
            identities = db.get("identities") or {}
            n_emb = sum(identity_embedding_count(db, i) for i in identities)
            gallery_empty = n_emb <= 0
            if decision_voice is not None:
                decision_voice.set_gallery_empty(gallery_empty)
            e2e_print(
                f"[INFO] Gallery refreshed after live enroll "
                f"(identities={len(identities)})"
            )
        else:
            e2e_print(f"[FAIL] Live enroll: {msg}")
        _reset_attempt(attempt, pad_buf, reason="enroll")

    _finished_sessions: dict[str, float] = {}
    _last_move_closer_t = -1e9
    _hit_max_attempts = False
    try:
        while not interrupt.is_set:
            # Terminal phases: wait for R or quit
            if attempt.phase in (
                E2EPhase.ACCEPT,
                E2EPhase.DENY,
                E2EPhase.CHALLENGE2_BLOCKED,
            ):
                tele.ensure_finished(attempt)  # logs/sends once per attempt
                _max_att = int(getattr(args, "max_attempts", 0) or 0)
                if _max_att > 0:
                    if attempt.session_id not in _finished_sessions:
                        _finished_sessions[attempt.session_id] = time.perf_counter()
                        e2e_print(
                            f"[PROTOCOL] try {len(_finished_sessions)}/{_max_att} done"
                        )
                    if (
                        len(_finished_sessions) >= _max_att
                        and time.perf_counter() - _finished_sessions[attempt.session_id] >= 3.0
                    ):
                        _hit_max_attempts = True
                        shutdown.request_stop("max_attempts")
                        break
                ok, frame, _seq = unpack_camera_read(cap.read())
                _publish_hud(
                    frame_ok=ok and frame is not None,
                    frame=frame if ok else None,
                )
                if shutdown.window_closed_requests_quit(
                    WINDOW, preview_window_closed(WINDOW)
                ):
                    break
                continue

            if attempt.auth_mode == "random_voice" and attempt.phase == E2EPhase.AWAITING_CHALLENGE2:
                attempt.phase = E2EPhase.CHALLENGE2_RUNNING
                binding = attempt.session_id
                if display_loop is not None:
                    display_loop.suspend()
                try:
                    sentence = pick_challenge_sentence(attempt.expected_identity or "", used=attempt.c2_used_sentence_ids)
                    result, _ = voice_runtime.run_utterance(
                        sentence, expected_user=attempt.expected_identity or "",
                        gallery=pipeline.enrollments, enrollment_index=pipeline.enrollment_index,
                        cap=cap, window=WINDOW, detector=detector, fasnet=fasnet, facenet=facenet,
                        poll_key=poll_key_code, stop_check=shutdown.stop_event.is_set,
                        preprocess=facenet_preprocess, min_query_embed_norm=RESEARCH_MIN_QUERY_EMBED_NORM,
                    )
                    if binding != attempt.session_id:
                        result = replace(result, passed=False, fail_reason="stale_challenge_response")
                    _finish_c2_attempt(attempt, result)
                except Exception as exc:
                    _finish_c2_attempt(attempt, C2Result(fail_reason="capture_error", error=f"{type(exc).__name__}: {exc}"))
                finally:
                    if display_loop is not None:
                        display_loop.resume()
                continue

            # Launch Challenge 1 when required (never in passive mode)
            if (
                attempt.auth_mode != "passive"
                and attempt.phase == E2EPhase.AWAITING_CHALLENGE1
            ):
                attempt.phase = E2EPhase.CHALLENGE1_RUNNING
                attempt.challenge1_note = "running..."
                attempt.log(
                    f"starting Challenge 1 (expected_identity={attempt.expected_identity})"
                )
                if display_loop is not None:
                    display_loop.suspend()
                try:
                    issued_session_id = attempt.session_id
                    attempt.c1_issued_session_id = issued_session_id
                    c1_timing = ResearchChallenge1Timing(
                        step_timeout_ms=float(args.c1_timeout_ms),
                        baseline_ms=float(args.c1_baseline_ms),
                        hold_ms=float(args.c1_hold_ms),
                        post_speech_pause_s=float(args.c1_post_speech_pause_s),
                        step_pause_s=float(getattr(args, "c1_step_pause_s", 2.5)),
                        recenter_between_steps=bool(
                            getattr(args, "c1_recenter_between_steps", False)
                        ),
                    )
                    c1 = run_research_challenge1_interactive(
                        pipeline,
                        cap,
                        window=WINDOW,
                        expected_identity=attempt.expected_identity,
                        timing=c1_timing,
                        speak=not args.no_tts,
                        interrupt_check=shutdown.stop_event.is_set,
                        stop_event=shutdown.stop_event,
                        n_steps=int(getattr(args, "c1_steps", RESEARCH_C1_N_STEPS)),
                        instructions=attempt.c1_planned_instructions,
                        binding_session_id=issued_session_id,
                        on_prompt=lambda i, n, d, seq: (
                            attempt.challenge_issued_utc.append(utc_now_iso()),
                            tele.on_challenge_prompt(attempt, i, n, d, seq),
                        ),
                        continuity_probe=(
                            None
                            if getattr(args, "no_c1_continuity_diag", False)
                            else C1ContinuityProbe(
                                reference_embeddings=list(
                                    attempt.c1_reference_embeddings
                                ),
                                enrollment_index=pipeline.enrollment_index,
                                expected_identity=attempt.expected_identity,
                                onnx_fwd=getattr(facenet, "_onnx_fwd", None),
                                log_fn=lambda m: attempt.log(m),
                                turned_reference=(((getattr(pipeline, "_enrollments", None) or {}).get("identities") or {}).get(attempt.expected_identity or "", {}) or {}).get("turned_embeddings"),
                            )
                        ),
                    )
                finally:
                    if display_loop is not None:
                        display_loop.resume()
                attempt.c1_ms = round(float(c1.wall_ms), 1)
                attempt.c1_step_results = list(c1.step_results)
                if c1_result_is_stale(
                    binding_session_id=c1.binding_session_id,
                    current_session_id=attempt.session_id,
                ):
                    attempt.phase = E2EPhase.DENY
                    attempt.last_decision = E2EDecision.DENY
                    attempt.last_reason = REASON_STALE_C1
                    _mark_session_final_decision(attempt)
                    attempt.log(
                        f"STALE_C1 binding={c1.binding_session_id} "
                        f"current={attempt.session_id} -> DENY"
                    )
                    continue
                gesture_ok = bool(c1.succeeded_gesture)
                fail = c1.fail_reason.value if c1.fail_reason else "NONE"
                if fail == "TIMEOUT":
                    attempt.timeout_count += 1
                c1_out = c1.outcome.decision.value if c1.outcome else "None"
                c1_reason = c1.outcome.reason if c1.outcome else ""
                attempt.challenge1_note = (
                    f"gesture={'OK' if gesture_ok else 'FAIL'} "
                    f"c1_diag={c1_out}/{c1_reason} fail={fail}"
                )
                attempt.log(attempt.challenge1_note)
                tele.on_challenge_result(
                    attempt,
                    passed=gesture_ok,
                    fail_reason=fail,
                    sequence=getattr(c1, "instructions", ()),
                )
                # Gesture-only gate; ignore C1 single-frame ACCEPT for final decision.
                # Ctrl+C during C1 sets fail_reason=CANCELLED via interrupt_check.
                if c1.fail_reason == Challenge1FailReason.CANCELLED:
                    attempt.phase = E2EPhase.DENY
                    attempt.last_decision = E2EDecision.DENY
                    attempt.last_reason = "challenge1_cancelled"
                    _mark_session_final_decision(attempt)
                    continue
                route = route_after_challenge1(
                    succeeded_gesture=gesture_ok,
                    fail_reason=fail,
                )
                attempt.last_decision = route.decision
                attempt.last_reason = route.reason
                attempt.phase = route.phase
                if route.phase == E2EPhase.RECENTERING_POST_C1:
                    attempt.post_challenge1 = True
                    attempt.invalid_retries = 0
                    attempt.distances_in_window.clear()
                    attempt.facenet_eval_diags.clear()
                    pad_buf.reset()
                    if recenter_enabled:
                        post_c1_recenter = PostC1RecenterTracker(config=recenter_cfg)
                        post_c1_recenter.start()
                        attempt.recenter_note = "face the camera"
                        attempt.log(
                            "post-C1: recenter before fresh PAD "
                            f"(max_abs_yaw={recenter_cfg.max_abs_yaw} "
                            f"hold_s={recenter_cfg.hold_s} "
                            f"timeout_s={recenter_cfg.timeout_s})"
                        )
                        if not args.no_tts:
                            speak_instruction("Face the camera", blocking=True)
                    else:
                        # Explicit A/B escape hatch — known failure mode if yawed.
                        attempt.phase = E2EPhase.COLLECTING_POST_C1_PAD
                        attempt.window_index = attempt.windows_completed + 1
                        attempt.last_reason = "challenge1_gesture_ok_collect_fresh_pad"
                        attempt.log(
                            f"post-C1: collecting fresh PAD window "
                            f"#{attempt.window_index} (recenter disabled)"
                        )
                elif route.phase == E2EPhase.COLLECTING_POST_C1_PAD:
                    attempt.post_challenge1 = True
                    attempt.invalid_retries = 0
                    pad_buf.reset()
                    attempt.distances_in_window.clear()
                    attempt.window_index = attempt.windows_completed + 1
                    attempt.log(
                        f"post-C1: collecting fresh PAD window #{attempt.window_index}"
                    )
                elif route.phase == E2EPhase.DENY:
                    _mark_session_final_decision(attempt)
                continue

            with profiler.stage("camera_read"):
                ok, frame, cam_seq = unpack_camera_read(cap.read())
            if not ok or frame is None or not frame_is_usable(frame):
                camera_state = "waiting_for_frames"
                _publish_hud(frame_ok=False, frame=frame if ok else None)
            else:
                camera_state = "frames_ok"
                is_fresh = cam_seq > last_camera_seq
                if is_fresh:
                    last_camera_seq = cam_seq
                now = time.perf_counter()
                auth_collecting = attempt.phase in (
                    E2EPhase.COLLECTING_PAD,
                    E2EPhase.COLLECTING_POST_C1_PAD,
                    E2EPhase.RETRY,
                    E2EPhase.RECENTERING_POST_C1,
                    E2EPhase.RECENTERING_UNSUPPORTED_POSE,
                )
                profiler.set_auth_window_active(auth_collecting)
                if not is_fresh:
                    _publish_hud(frame_ok=True, perf_now=now, frame=frame)
                    continue
                frame_seq = None
                if now - last_eval_t >= eval_interval_s:
                    last_eval_t = now
                    attempt.frame_seq += 1
                    frame_seq = attempt.frame_seq
                    with profiler.stage("scrfd"):
                        det = detector.detect(frame)
                    if auth_collecting:
                        profiler.note_auth_eval_frame()
                    face_count = int(det.face_count)
                    face_decision = det.decision.value
                    live_distance = None
                    live_recognized = None
                    live_matched_name = None
                    box_xyxy = None

                    fas_class: str | None = None
                    real_avg: float | None = None
                    spoof_c: float | None = None
                    fas_err: str | None = None

                    collecting = attempt.phase in (
                        E2EPhase.COLLECTING_PAD,
                        E2EPhase.COLLECTING_POST_C1_PAD,
                        E2EPhase.RETRY,
                    )
                    if collecting and attempt.phase == E2EPhase.RETRY:
                        attempt.phase = (
                            E2EPhase.COLLECTING_POST_C1_PAD
                            if attempt.post_challenge1
                            else E2EPhase.COLLECTING_PAD
                        )

                    # Return-to-center (post-C1 or unsupported-pose): no PAD/FaceNet yet.
                    if attempt.phase in (
                        E2EPhase.RECENTERING_POST_C1,
                        E2EPhase.RECENTERING_UNSUPPORTED_POSE,
                    ):
                        yaw_now: float | None = None
                        if (
                            face_decision == "FACE_OK"
                            and face_count == 1
                            and det.faces
                        ):
                            f0 = det.faces[0]
                            box_xyxy = (
                                int(f0.x1),
                                int(f0.y1),
                                int(f0.x2),
                                int(f0.y2),
                            )
                            _lm = getattr(f0, "landmarks", None)
                            pose = (
                                pose_from_landmarks(_lm)
                                if _lm is not None
                                else None
                            )
                            yaw_now = float(pose.yaw) if pose is not None else None
                            # Live FasNet for HUD only — not entered into PAD buffer.
                            with profiler.stage("fasnet"):
                                fas = fasnet.analyze_full_frame(frame, f0.bbox)
                            attempt.live_fasnet_class = fas.predicted_class.value
                            attempt.live_fasnet_real = fas.real_score_avg
                            attempt.live_fasnet_spoof = fas.spoof_score_combined
                        if post_c1_recenter is None:
                            post_c1_recenter = PostC1RecenterTracker(
                                config=recenter_cfg
                            )
                            post_c1_recenter.start()
                            if (
                                attempt.phase == E2EPhase.RECENTERING_UNSUPPORTED_POSE
                                and not args.no_tts
                            ):
                                speak_instruction("Face the camera", blocking=True)
                        rc = post_c1_recenter.observe(
                            face_count=face_count if face_decision == "FACE_OK" else 0,
                            yaw=yaw_now,
                        )
                        yaw_s = f"{yaw_now:+.3f}" if yaw_now is not None else "—"
                        attempt.recenter_note = (
                            f"{rc.value} yaw={yaw_s} "
                            f"hold={post_c1_recenter.hold_elapsed_s:.2f}/"
                            f"{recenter_cfg.hold_s:.2f}s "
                            f"t={post_c1_recenter.elapsed_s:.1f}/"
                            f"{recenter_cfg.timeout_s:.1f}s"
                        )
                        if rc == RecenterStatus.READY:
                            # Always a fresh PAD/identity window — no inherited L2.
                            recenter_from = attempt.phase
                            if recenter_from == E2EPhase.RECENTERING_POST_C1:
                                attempt.phase = E2EPhase.COLLECTING_POST_C1_PAD
                            else:
                                attempt.phase = (
                                    E2EPhase.COLLECTING_POST_C1_PAD
                                    if attempt.post_challenge1
                                    else E2EPhase.COLLECTING_PAD
                                )
                            attempt.window_index = attempt.windows_completed + 1
                            attempt.last_reason = (
                                "pose_recenter_ok_collect_fresh_pad"
                            )
                            attempt.invalid_retries = 0
                            attempt.unsupported_pose_count = 0
                            attempt.other_invalid_count = 0
                            attempt.identity = None
                            attempt.last_facenet_frame_seq = None
                            attempt.last_facenet_embed_norm = None
                            attempt.last_evidence_freshness = "missing"
                            pad_buf.reset()
                            attempt.distances_in_window.clear()
                            attempt.facenet_eval_diags.clear()
                            attempt._prev_facenet_l2 = None
                            attempt._prev_facenet_norm = None
                            attempt._prev_facenet_frame_seq = None
                            attempt.log(
                                f"pose recenter READY yaw={yaw_s} — "
                                f"collecting fresh PAD window #{attempt.window_index} "
                                f"phase={attempt.phase.value} "
                                "(evidence cleared; continuity still required)"
                            )
                            post_c1_recenter = None
                        elif rc == RecenterStatus.TIMEOUT:
                            attempt.phase = E2EPhase.DENY
                            attempt.last_decision = E2EDecision.DENY
                            attempt.last_reason = "pose_recenter_timeout"
                            attempt.timeout_count += 1
                            _mark_session_final_decision(attempt)
                            attempt.distances_in_window.clear()
                            attempt.facenet_eval_diags.clear()
                            attempt.log(
                                f"pose recenter TIMEOUT yaw={yaw_s} — DENY "
                                "(fail closed; FaceNet evidence gates unchanged)"
                            )
                            post_c1_recenter = None
                        # Skip FaceNet/PAD accumulation while recentering.
                    elif (
                        collecting
                        and face_decision == "FACE_OK"
                        and face_count == 1
                        and det.faces
                        and face_too_small_for_enroll(det)
                    ):
                        # Too far (same interocular gate as enrollment): no
                        # decision on a small face; restart the window and ask
                        # the person to come closer.
                        if pad_buf.n_frames() > 0:
                            pad_buf.reset()
                            attempt.distances_in_window.clear()
                        if now - _last_move_closer_t >= ENROLL_HINT_COOLDOWN_S:
                            _last_move_closer_t = now
                            attempt.log("face too small -> 'move closer' (window restarted)")
                            if not args.no_tts:
                                speak_instruction(ENROLL_PHRASE_MOVE_CLOSER)
                    elif (
                        collecting
                        and face_decision == "FACE_OK"
                        and face_count == 1
                        and det.faces
                    ):
                        f0 = det.faces[0]
                        box_xyxy = (int(f0.x1), int(f0.y1), int(f0.x2), int(f0.y2))
                        # FasNet on full frame (native crops) - always for PAD.
                        with profiler.stage("fasnet"):
                            fas = fasnet.analyze_full_frame(frame, f0.bbox)
                        fas_err = fas.error
                        fas_class = fas.predicted_class.value
                        real_avg = fas.real_score_avg
                        spoof_c = fas.spoof_score_combined
                        attempt.live_fasnet_class = fas_class
                        attempt.live_fasnet_real = real_avg
                        attempt.live_fasnet_spoof = spoof_c

                        # Research fail-closed FaceNet evidence.
                        # Default/opencv: DeepFace conf<=0 fallback never enters
                        # distances_in_window.
                        # Optional scrfd_align: SCRFD 5-pt warp → ONNX (no OpenCV
                        # redetect); use with proposed SCRFD gallery.
                        crop = _crop_face(frame, f0)
                        _lm = getattr(f0, "landmarks", None)
                        pose = (
                            pose_from_landmarks(_lm)
                            if _lm is not None
                            else None
                        )
                        preprocess_mode = str(
                            getattr(args, "facenet_preprocess", "opencv")
                        ).strip().lower()
                        with profiler.stage("facenet"):
                            if preprocess_mode == "scrfd_align":
                                ev = evaluate_research_facenet_evidence_scrfd(
                                    frame,
                                    _lm,
                                    onnx_fwd=facenet._onnx_fwd,
                                    min_query_embed_norm=RESEARCH_MIN_QUERY_EMBED_NORM,
                                )
                            else:
                                ev = evaluate_research_facenet_evidence(
                                    crop,
                                    facenet=facenet,
                                    opencv_extract_diag_fn=opencv_extract_diag,
                                    min_query_embed_norm=RESEARCH_MIN_QUERY_EMBED_NORM,
                                )
                        if not ev.usable_for_match:
                            attempt.last_evidence_freshness = f"invalid:{ev.status}"
                            if reason_is_unsupported_pose(ev.reason):
                                attempt.unsupported_pose_count += 1
                            else:
                                attempt.other_invalid_count += 1
                            attempt.log(
                                f"FACENET_INVALID frame=#{frame_seq} "
                                f"window=#{attempt.window_index} "
                                f"status={ev.status} reason={ev.reason} "
                                f"ocv_conf={ev.opencv_confidence} "
                                f"ocv_eyes={ev.opencv_has_eyes} "
                                f"(omitted from identity window evidence)"
                            )
                            if diag_capture_dir is not None and (
                                capture_once or diag_capture_mode in ("suspect", "all")
                            ):
                                stem = (
                                    f"{utc_now_iso().replace(':', '')}"
                                    f"_f{frame_seq}_w{attempt.window_index}_invalid"
                                )
                                fa = ev.opencv_facial_area or {}
                                paths = save_diag_capture(
                                    diag_capture_dir,
                                    frame_bgr=frame,
                                    crop_bgr=crop,
                                    meta={
                                        "attempt_id": attempt.attempt_id,
                                        "status": ev.status,
                                        "reason": ev.reason,
                                        "opencv_confidence": ev.opencv_confidence,
                                        "opencv_has_eyes": ev.opencv_has_eyes,
                                        "yaw": (
                                            pose.yaw
                                            if pose
                                            else fa.get("yaw")
                                        ),
                                        "pitch": (
                                            pose.pitch
                                            if pose
                                            else fa.get("pitch")
                                        ),
                                        "interocular": (
                                            pose.interocular
                                            if pose
                                            else fa.get("interocular")
                                        ),
                                        "opencv_facial_area": fa,
                                        "post_challenge1": attempt.post_challenge1,
                                        "phase": attempt.phase.value,
                                        "unsupported_pose": reason_is_unsupported_pose(
                                            ev.reason
                                        ),
                                    },
                                    stem=stem,
                                )
                                attempt.log(
                                    f"DIAG_CAPTURE wrote {[str(p.name) for p in paths]}"
                                )
                                capture_once = False
                        else:
                            emb = ev.embedding
                            assert emb is not None
                            emb_norm = float(ev.embed_norm or 0.0)
                            attempt.last_facenet_embed_norm = emb_norm
                            if not attempt.post_challenge1:
                                refs = attempt.c1_reference_embeddings
                                refs.append(list(emb))
                                del refs[:-C1_CONT_REF_MAX]
                            match = match_identity(
                                emb,
                                pipeline.enrollments,
                                threshold=MATCH_THRESHOLD,
                                enrollment_index=pipeline.enrollment_index,
                            )
                            if match.best_distance is not None:
                                hit = nearest_gallery_hit(
                                    emb, pipeline.enrollment_index
                                )
                                l2_f = float(match.best_distance)
                                dirty_hit, dirty_reason = (
                                    match_to_low_norm_gallery_is_invalid(
                                        gallery_norm=hit.gallery_norm,
                                        distance=l2_f,
                                    )
                                )
                                live_distance = match.best_distance
                                # Optional extra opencv dump when verbose.
                                ocv_conf = ev.opencv_confidence
                                ocv_eyes = ev.opencv_has_eyes
                                if diag_opencv_always and crop is not None:
                                    try:
                                        ocv = opencv_extract_diag(crop)
                                        ocv_conf = ocv.get("confidence", ocv_conf)
                                        ocv_eyes = ocv.get("has_eyes", ocv_eyes)
                                    except Exception:  # noqa: BLE001
                                        pass
                                collapsed = suspect_collapsed_embed(
                                    embed_norm=emb_norm,
                                    l2=l2_f,
                                    gallery_norm=hit.gallery_norm,
                                    opencv_confidence=ocv_conf,
                                    opencv_has_eyes=ocv_eyes,
                                )
                                crop_hash = (
                                    crop_content_sha256_12(crop)
                                    if crop is not None
                                    else None
                                )
                                if dirty_hit:
                                    # Real face + OpenCV conf>0 can still hit dirty
                                    # gallery[22]-class vectors (frames #5/#27).
                                    live_recognized = False
                                    attempt.last_evidence_freshness = (
                                        "invalid:low_norm_gallery_hit"
                                    )
                                    attempt.log(
                                        f"FACENET_INVALID frame=#{frame_seq} "
                                        f"window=#{attempt.window_index} "
                                        f"status=invalid_low_norm_gallery_hit "
                                        f"reason={dirty_reason} "
                                        f"gal_idx={hit.gallery_index} "
                                        f"L2={l2_f:.4f} emb_norm={emb_norm:.3f} "
                                        f"ocv_conf={ocv_conf} ocv_eyes={ocv_eyes} "
                                        f"(omitted from identity window evidence)"
                                    )
                                    if diag_capture_dir is not None and (
                                        capture_once
                                        or diag_capture_mode in ("suspect", "all")
                                        or collapsed
                                    ):
                                        stem = (
                                            f"{utc_now_iso().replace(':', '')}"
                                            f"_f{frame_seq}_w{attempt.window_index}"
                                            f"_dirtygal"
                                        )
                                        paths = save_diag_capture(
                                            diag_capture_dir,
                                            frame_bgr=frame,
                                            crop_bgr=crop,
                                            meta={
                                                "attempt_id": attempt.attempt_id,
                                                "status": "invalid_low_norm_gallery_hit",
                                                "reason": dirty_reason,
                                                "gallery_index": hit.gallery_index,
                                                "gallery_norm": hit.gallery_norm,
                                                "l2": l2_f,
                                                "embed_norm": emb_norm,
                                                "opencv_confidence": ocv_conf,
                                                "opencv_has_eyes": ocv_eyes,
                                            },
                                            stem=stem,
                                        )
                                        attempt.log(
                                            "DIAG_CAPTURE wrote "
                                            f"{[str(p.name) for p in paths]}"
                                        )
                                        capture_once = False
                                else:
                                    live_recognized = bool(match.recognized)
                                    live_matched_name = (
                                        match.identity
                                        or match.best_identity_candidate
                                        or match.display_name
                                    )
                                    attempt.last_facenet_frame_seq = frame_seq
                                    attempt.last_evidence_freshness = "fresh_valid"
                                    rich = FaceNetEvalDiag(
                                        frame_seq=frame_seq,
                                        window_index=attempt.window_index,
                                        face_count=face_count,
                                        face_decision=face_decision,
                                        bbox_xyxy=box_xyxy,
                                        yaw=pose.yaw if pose else None,
                                        pitch=pose.pitch if pose else None,
                                        interocular=(
                                            pose.interocular if pose else None
                                        ),
                                        crop_w=(
                                            int(crop.shape[1])
                                            if crop is not None
                                            else None
                                        ),
                                        crop_h=(
                                            int(crop.shape[0])
                                            if crop is not None
                                            else None
                                        ),
                                        crop_mean=ev.crop_mean,
                                        crop_std=ev.crop_std,
                                        crop_sha256_12=crop_hash,
                                        embed_norm=emb_norm,
                                        l2=l2_f,
                                        recognized=bool(match.recognized),
                                        cand=match.best_identity_candidate,
                                        gallery_index=hit.gallery_index,
                                        gallery_norm=hit.gallery_norm,
                                        opencv_extract_confidence=ocv_conf,
                                        opencv_has_eyes=ocv_eyes,
                                        opencv_facial_area=ev.opencv_facial_area,
                                        suspect_collapsed_embed=collapsed,
                                        evidence_tag="valid_evidence",
                                        freshness="fresh_valid",
                                    )
                                    diag = {
                                        "frame_seq": frame_seq,
                                        "l2": l2_f,
                                        "recognized": bool(match.recognized),
                                        "cand": match.best_identity_candidate,
                                        "embed_norm": emb_norm,
                                        "gallery_index": hit.gallery_index,
                                        "gallery_norm": hit.gallery_norm,
                                        "yaw": rich.yaw,
                                        "pitch": rich.pitch,
                                        "crop_sha256_12": crop_hash,
                                        "suspect_collapsed": collapsed,
                                        "evidence_status": "valid",
                                        "window": attempt.window_index,
                                        "attempt_id": attempt.attempt_id,
                                    }
                                    if collecting:
                                        attempt.distances_in_window.append(
                                            (
                                                l2_f,
                                                match.best_identity_candidate
                                                or match.identity,
                                            )
                                        )
                                        attempt.facenet_eval_diags.append(diag)
                                        attempt.log(
                                            f"FACENET_EVAL frame=#{frame_seq} "
                                            f"window=#{attempt.window_index} "
                                            f"L2={l2_f:.4f} "
                                            f"rec={match.recognized} "
                                            f"cand={match.best_identity_candidate} "
                                            f"emb_norm={emb_norm:.3f} "
                                            f"gal_idx={hit.gallery_index} "
                                            f"gal_norm={hit.gallery_norm} "
                                            f"yaw={rich.yaw} pitch={rich.pitch} "
                                            f"fresh=fresh_valid"
                                        )
                                        attempt.log(diag_to_log_line(rich))
                                        _note_facenet_continuity(
                                            attempt,
                                            frame_seq=frame_seq,
                                            l2=l2_f,
                                            emb_norm=emb_norm,
                                        )
                                    do_capture = bool(
                                        diag_capture_dir is not None
                                        and (
                                            capture_once
                                            or diag_capture_mode == "all"
                                            or (
                                                diag_capture_mode == "suspect"
                                                and collapsed
                                            )
                                            or (
                                                diag_capture_mode == "key"
                                                and capture_once
                                            )
                                        )
                                    )
                                    if do_capture and diag_capture_dir is not None:
                                        stem = (
                                            f"{utc_now_iso().replace(':', '')}"
                                            f"_f{frame_seq}_w{attempt.window_index}"
                                        )
                                        paths = save_diag_capture(
                                            diag_capture_dir,
                                            frame_bgr=frame,
                                            crop_bgr=crop,
                                            meta={
                                                "attempt_id": attempt.attempt_id,
                                                **{
                                                    k: (
                                                        list(v)
                                                        if isinstance(v, tuple)
                                                        else v
                                                    )
                                                    for k, v in rich.__dict__.items()
                                                },
                                            },
                                            stem=stem,
                                        )
                                        attempt.log(
                                            "DIAG_CAPTURE wrote "
                                            f"{[str(p.name) for p in paths]}"
                                        )
                                        capture_once = False
                    elif face_decision != "FACE_OK":
                        fas_class = None
                        attempt.live_fasnet_class = None
                        attempt.live_fasnet_real = None
                        attempt.live_fasnet_spoof = None
                        attempt.last_evidence_freshness = "no_face"

                    if collecting:
                        with profiler.stage("pad_decision"):
                            row = eval_from_observation(
                                face_decision=face_decision,
                                fasnet_native_class=fas_class,
                                fasnet_real_score_avg=real_avg,
                                fasnet_spoof_score_combined=spoof_c,
                                fasnet_error=fas_err,
                            )
                            if (
                                face_decision == "FACE_OK"
                                and fas_class == FasNetClass.ERROR.value
                            ):
                                row["fasnet_native_class"] = "ERROR"
                            n_before = pad_buf.n_frames()
                            win = pad_buf.add(perf_t=now, eval_row=row)
                            if win is not None:
                                _apply_pad_route(
                                    attempt,
                                    pad_buf,
                                    win.state,
                                    win.median_real,
                                    win.n_valid,
                                    n_frames=win.n_frames,
                                )
                            elif n_before == 0 and pad_buf.n_frames() == 1:
                                # Timer reset: first observation of a new window.
                                attempt.log(
                                    f"PAD window #{attempt.window_index} started "
                                    f"(post_c1={attempt.post_challenge1})"
                                )

                with profiler.stage("hud_imshow"):
                    _publish_hud(frame_ok=True, perf_now=now, frame=frame)

            if interrupt.is_set:
                break
    finally:
        if not shutdown._reason:
            shutdown._reason = interrupt.signal_reason() or "session_finally"
        shutdown.run_shutdown(ROBOT_STEP_BUDGET_S)
        attempt.log(
            f"session end phase={attempt.phase.value} "
            f"decision={attempt.last_decision.value} reason={attempt.last_reason}"
        )
        if profiler.enabled:
            print(profiler.report(), file=sys.stderr)
    if int(getattr(args, "max_attempts", 0) or 0) > 0 and not _hit_max_attempts:
        return EXIT_USER_QUIT  # user closed early: protocol wrapper stops
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "LOCAL RESEARCH end-to-end auth test: frozen 5s FasNet PAD + FaceNet "
            "9.0 + Challenge 1. Challenge 2 not implemented. Default live auth unchanged."
        )
    )
    def _parse_camera(value: str) -> str | int:
        if str(value).strip().lower() == "robot":
            return "robot"
        return int(value)

    p.add_argument(
        "--camera",
        type=_parse_camera,
        default=0,
        help="Webcam index (default 0) or 'robot' with --robot-ip",
    )
    p.add_argument(
        "--robot-ip",
        default="",
        help="Yanshee robot IPv4 (required for --camera robot or --robot-voice)",
    )
    p.add_argument(
        "--robot-resolution",
        default="640x480",
        help="MJPEG resolution when opening robot stream (default 640x480)",
    )
    p.add_argument(
        "--robot-force",
        action="store_true",
        help="Use an already-open robot MJPEG stream instead of refusing",
    )
    p.add_argument(
        "--robot-voice",
        action="store_true",
        help="Speak prompts and decisions on the robot (requires --robot-ip)",
    )
    p.add_argument(
        "--robot-voice-detail",
        choices=["minimal", "full"],
        default="minimal",
        help="DENY phrasing on robot: minimal (default) or full demo reasons",
    )
    p.add_argument(
        "--robot-volume",
        type=int,
        default=None,
        metavar="N",
        help="Set robot speaker volume 0-100 at session start; restored on exit",
    )
    p.add_argument(
        "--no-laptop-fallback",
        action="store_true",
        help="With --robot-voice: do not fall back to laptop TTS on failure",
    )
    p.add_argument(
        "--robot-neck-center",
        type=int,
        default=90,
        help="Target NeckLR when --camera robot (default 90, clamped 45..135)",
    )
    p.add_argument(
        "--no-robot-center-head",
        action="store_true",
        help="Disable automatic NeckLR centering at each attempt start",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Record per-stage timing summary at session end (stderr)",
    )
    p.add_argument("--enrollment-db", type=Path, default=DEFAULT_ENROLLMENT_PATH,
        help="Deprecated: ignored; gallery is enrollments_live.json only",
    )
    p.add_argument(
        "--no-c1-continuity-diag",
        action="store_true",
        help="Disable log-only C1 identity-continuity diagnostics (C1_CONT lines)",
    )
    p.add_argument(
        "--min-interval-ms",
        type=float,
        default=100.0,
        help="Min ms between FasNet/FaceNet evaluations",
    )
    p.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable Challenge 1 spoken instructions",
    )
    p.add_argument("--c2-assets", type=Path, default=C2_ASSETS, help="Local C2 model directory")
    p.add_argument("--c2-device", choices=["auto", "cuda", "cpu"], default="auto", help="C2 ASR device")
    p.add_argument("--c2-asr-model", choices=["small.en", "base.en"], default="small.en", help="Local C2 ASR model")
    p.add_argument("--c2-mic", type=int, default=None, help="C2 microphone device index")
    p.add_argument(
        "--max-attempts",
        type=int,
        default=0,
        help="Stop automatically after N finished tries (0 = run until quit).",
    )
    p.add_argument(
        "--mode",
        choices=["challenge", "passive", "active", "fixed", "random", "random_voice"],
        default="challenge",
        help=(
            "Research comparison: passive = no Challenge 1; fixed = Challenge 1 "
            "every session, fixed LEFT[/RIGHT]; random = C1 required before acceptance; "
            "random_voice = C1 then voice if still uncertain; challenge/active = legacy "
            "(Challenge 1 only when PAD/identity UNCERTAIN)"
        ),
    )
    add_attempt_log_cli_args(p)  # --label, --attempt-log-dir
    add_session_research_cli_args(p)
    add_live_enroll_cli_args(p)
    p.add_argument(
        "--webots-host",
        default=None,
        help="Send decision events to a Webots controller at this host (default: OFF)",
    )
    p.add_argument(
        "--webots-port",
        type=int,
        default=WEBOTS_DEFAULT_PORT,
        help="Webots decision listener port (default %(default)s)",
    )
    p.add_argument(
        "--webots-preview",
        action="store_true",
        help="Also send a small webcam preview (~160x120, ~5 fps) to the Webots "
        "robot display (default: OFF; host = --webots-host or 127.0.0.1)",
    )
    p.add_argument(
        "--webots-preview-port",
        type=int,
        default=DEFAULT_PREVIEW_PORT,
        help="Webots preview listener port (default %(default)s)",
    )
    p.add_argument(
        "--c1-steps",
        type=int,
        choices=[1, 2],
        default=RESEARCH_C1_N_STEPS,
        help=(
            "Challenge 1 length: 2 = ordered LEFT/RIGHT pair in random order "
            "(default, Webots demo); 1 = single LEFT or RIGHT"
        ),
    )
    p.add_argument(
        "--c1-timeout-ms",
        type=float,
        default=RESEARCH_C1_STEP_TIMEOUT_MS,
        help="Research Challenge 1 move-window ms after speech (default 18000)",
    )
    p.add_argument(
        "--c1-baseline-ms",
        type=float,
        default=700.0,
        help="Research Challenge 1 baseline settle ms before instruction",
    )
    p.add_argument(
        "--c1-hold-ms",
        type=float,
        default=400.0,
        help="Research Challenge 1 hold ms at target pose",
    )
    p.add_argument(
        "--c1-post-speech-pause-s",
        type=float,
        default=0.35,
        help="Pause after TTS before move window opens",
    )
    p.add_argument(
        "--c1-step-pause-s",
        type=float,
        default=2.5,
        help="Pause between Challenge 1 steps after hold (0 = off; default 2.5)",
    )
    p.add_argument(
        "--c1-recenter-between-steps",
        action="store_true",
        help="Before inter-step pause, wait for yaw near center (bounded timeout)",
    )
    p.add_argument(
        "--post-c1-recenter-timeout-s",
        type=float,
        default=DEFAULT_POST_C1_RECENTER_TIMEOUT_S,
        help="Max seconds to reacquire frontal pose after Challenge 1 (fail closed)",
    )
    p.add_argument(
        "--post-c1-recenter-hold-s",
        type=float,
        default=DEFAULT_POST_C1_RECENTER_HOLD_S,
        help="Seconds of continuous frontal pose required before post-C1 PAD",
    )
    p.add_argument(
        "--post-c1-recenter-max-abs-yaw",
        type=float,
        default=DEFAULT_POST_C1_RECENTER_MAX_ABS_YAW,
        help=(
            "SCRFD landmark |yaw| band for facing-camera after C1 "
            "(pose reacquire only; not a FaceNet threshold)"
        ),
    )
    p.add_argument(
        "--no-post-c1-recenter",
        action="store_true",
        help=(
            "Disable post-C1 return-to-center (A/B only; known DeepFace "
            "profile-crop failure mode)"
        ),
    )
    p.add_argument(
        "--facenet-preprocess",
        choices=["opencv", "scrfd_align"],
        default="scrfd_align",
        help=(
            "Research FaceNet preprocess: 'scrfd_align' (default, matches live enroll) "
            "or legacy 'opencv' (SCRFD-crop + DeepFace OpenCV redetect)"
        ),
    )
    p.add_argument(
        "--facenet-window-agg",
        choices=[IDENTITY_AGG_MIN, IDENTITY_AGG_MEDIAN],
        default=IDENTITY_AGG_MEDIAN,
        help=(
            "Research FaceNet PAD-window aggregation: "
            "'median' (default, matches live enroll) or legacy 'min' "
            "(MATCH iff min L2 < 9.0). Does not change gallery or threshold."
        ),
    )
    p.add_argument(
        "--facenet-diag-opencv",
        action="store_true",
        help=(
            "Research: always log DeepFace opencv extract_faces confidence/eyes "
            "(extra cost). Otherwise only on emb_norm<6.5 or L2<5."
        ),
    )
    p.add_argument(
        "--facenet-diag-capture-dir",
        type=Path,
        default=None,
        help=(
            "Opt-in local directory for frame/crop JPEG + JSON sidecars on "
            "suspect collapsed embeds or when pressing C. Never uploads."
        ),
    )
    p.add_argument(
        "--facenet-diag-capture-mode",
        choices=["suspect", "key", "all"],
        default="suspect",
        help=(
            "When --facenet-diag-capture-dir is set: save on suspect collapses "
            "(default), only on C key, or every FaceNet eval (noisy)."
        ),
    )
    p.add_argument(
        "--no-console-handler",
        action="store_true",
        help="Do not install Windows SetConsoleCtrlHandler (debug native crashes)",
    )
    p.add_argument(
        "--display-thread",
        action="store_true",
        help="Draw HUD on a background display thread (default: main thread)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    install_crash_trace_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if handle_live_clear_cli(args):
        return 0
    interrupt = InterruptFlag()
    shutdown = SessionShutdown(interrupt)
    install_stack_diagnostics(interrupt)
    if not getattr(args, "no_console_handler", False):
        shutdown.install_windows_console_handler()
    code = 0

    def _run() -> None:
        nonlocal code
        code = run_session(args, interrupt, shutdown)

    run_with_interrupt_guard(_run, interrupt)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
