"""Simple + detailed HUD helpers for live_research_e2e_auth (no GUI deps beyond OpenCV types)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from research_e2e_decision import E2EPhase
from research_e2e_pad import FROZEN_PAD_WINDOW_S

# BGR colors aligned with Webots robot states (event_parser body colours).
HUD_CHECKING = (191, 115, 38)
HUD_ACCEPT = (51, 191, 26)
HUD_DENY = (26, 26, 217)
HUD_CHALLENGE = (0, 140, 255)
HUD_RETRY = (0, 217, 255)
HUD_ENROLLING = (184, 71, 140)
HUD_ENROLLED = (140, 158, 71)
HUD_WHITE = (240, 240, 240)
HUD_PANEL = (28, 28, 28)


def plain_language_reason(
    *,
    reason: str,
    phase: E2EPhase,
    face_decision: str = "",
    face_count: int = 0,
    pad_state: str = "",
) -> str:
    """Map internal reason codes to one short user-facing line."""
    r = (reason or "").lower()
    if phase == E2EPhase.ACCEPT or r in ("joint_confident_real_and_match",):
        return "Passed"
    if "pad_spoof" in r or pad_state == "SPOOF":
        return "Not a live face"
    if "pad_invalid" in r or pad_state in ("INVALID", "ERROR"):
        return "Not a live face"
    if "unknown_identity" in r:
        return "Face not recognized"
    if "identity_unavailable" in r or "continuity" in r:
        return "Face not recognized"
    if "no_face" in r or face_decision in ("NO_FACE",) or face_count == 0:
        return "No face"
    if "face_too_small" in r or face_decision == "FACE_TOO_SMALL":
        return "Face too small"
    if "multiple" in r or face_count > 1:
        return "Only one person please"
    if "challenge1" in r or phase == E2EPhase.CHALLENGE1_RUNNING:
        return "Complete the head movement"
    if phase in (E2EPhase.RECENTERING_POST_C1, E2EPhase.RECENTERING_UNSUPPORTED_POSE):
        return "Look at the camera"
    if "pose_recenter" in r:
        return "Look at the camera"
    if phase == E2EPhase.RETRY or "retry" in r:
        return "Try again"
    if r in ("starting", "reset", ""):
        return "Checking…"
    return reason.replace("_", " ")[:48]


@dataclass(frozen=True)
class SimpleHudModel:
    status_word: str
    reason_line: str
    live_score: str
    identity_line: str
    time_to_decision_s: str
    mode_label: str
    title_color: tuple[int, int, int]


def build_simple_hud_model(
    *,
    phase: E2EPhase,
    last_reason: str,
    auth_mode: str,
    pad_remain_s: float,
    live_fasnet_real: float | None,
    live_distance: float | None,
    live_recognized: bool | None,
    identity_name: str | None,
    face_decision: str,
    face_count: int,
    pad_state: str,
    challenge1_note: str = "",
    enroll_count: int | None = None,
    enroll_target: int | None = None,
) -> SimpleHudModel:
    if enroll_count is not None and enroll_target is not None:
        status = f"ENROLLING {enroll_count}/{enroll_target}"
        color = HUD_ENROLLING
    elif phase == E2EPhase.ACCEPT:
        status, color = "ACCEPTED", HUD_ACCEPT
    elif phase in (E2EPhase.DENY, E2EPhase.CHALLENGE2_BLOCKED):
        status, color = "DENIED", HUD_DENY
    elif phase == E2EPhase.RETRY:
        status, color = "RETRY", HUD_RETRY
    elif phase in (E2EPhase.AWAITING_CHALLENGE1, E2EPhase.CHALLENGE1_RUNNING):
        status, color = "CHALLENGE", HUD_CHALLENGE
    else:
        status, color = "CHECKING", HUD_CHECKING

    if phase in (E2EPhase.AWAITING_CHALLENGE1, E2EPhase.CHALLENGE1_RUNNING):
        reason = challenge1_note or "Follow the spoken direction"
    else:
        reason = plain_language_reason(
            reason=last_reason,
            phase=phase,
            face_decision=face_decision,
            face_count=face_count,
            pad_state=pad_state,
        )

    live_s = f"{live_fasnet_real:.2f}" if live_fasnet_real is not None else "—"
    if identity_name:
        id_line = identity_name
    elif live_distance is not None:
        tag = "match" if live_recognized else "unknown"
        id_line = f"L2 {live_distance:.1f} ({tag})"
    else:
        id_line = "—"

    if phase in (E2EPhase.ACCEPT, E2EPhase.DENY, E2EPhase.CHALLENGE2_BLOCKED):
        t_dec = "0"
    else:
        t_dec = f"{max(0.0, pad_remain_s):.0f}"

    mode = "passive" if auth_mode == "passive" else "challenge"
    return SimpleHudModel(
        status_word=status,
        reason_line=reason,
        live_score=live_s,
        identity_line=id_line,
        time_to_decision_s=t_dec,
        mode_label=mode,
        title_color=color,
    )


def draw_simple_hud_panel(
    frame: np.ndarray,
    model: SimpleHudModel,
    *,
    panel_w: int = 300,
) -> None:
    """Draw compact left panel on frame (mutates frame)."""
    h, _w = frame.shape[:2]
    x0, y0 = 8, 8
    x1 = x0 + panel_w
    overlay = frame.copy()
    import cv2

    cv2.rectangle(overlay, (x0, y0), (x1, h - 8), HUD_PANEL, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    def put(text: str, y: int, color=HUD_WHITE, scale: float = 0.5, thick: int = 1) -> int:
        cv2.putText(
            frame,
            text[:56],
            (x0 + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thick,
            cv2.LINE_AA,
        )
        return y + int(26 * max(0.85, scale / 0.5))

    y = y0 + 36
    y = put(model.status_word, y, model.title_color, 0.95, 2)
    y = put(model.reason_line, y, HUD_WHITE, 0.48, 1)
    y += 6
    y = put(f"Live score: {model.live_score}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Identity: {model.identity_line}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Time to decision: {model.time_to_decision_s}s", y, HUD_WHITE, 0.44, 1)
    put(f"Mode: {model.mode_label}", y, HUD_WHITE, 0.38, 1)
    put("Q/R  D=details", h - 18, HUD_WHITE, 0.38, 1)
