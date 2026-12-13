"""Simple + detailed HUD helpers for live_research_e2e_auth (no GUI deps beyond OpenCV types)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from research_e2e_decision import IDENTITY_CONFIDENT_MATCH_L2, E2EPhase
from research_e2e_pad import FROZEN_PAD_WINDOW_S

# Must match live_enrollment.LIVE_ENROLL_TIMEOUT_S (display only).
HUD_ENROLL_TOTAL_S = 25.0
HUD_EMPTY_GALLERY_HINT = (
    "No one is registered yet. Please press E to register."
)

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
HUD_BAR_BG = (60, 60, 60)
HUD_BAR_FG = (0, 200, 255)

C2_REASON_MESSAGES = {
    'no_voice_enrollment': 'Voice enrollment is required.',
    'models_unavailable': 'Voice check is unavailable.',
    'tts_unavailable': 'Voice prompt is unavailable.',
    'post_c1_still_uncertain': 'Still uncertain after head movement.',
    'wrong_words': 'The sentence did not match.',
    'wrong_speaker': 'Voice not recognized.',
    'no_lip_sync': 'Lip motion did not match the audio.',
    'no_speech': 'No clear speech detected.',
    'timeout': 'Voice response timed out.',
    'face_evidence_unavailable': 'Face check is unavailable.',
    'audio_error': 'Microphone recording failed.',
    'capture_error': 'Voice capture failed.',
    'analysis_error': 'Voice check failed.',
    'analysis_timeout': 'Voice check timed out.',
    'response_before_challenge': 'Voice response started too early.',
    'identity_mismatch': 'Face not recognized.',
    'face_lost': 'Please keep your face in view.',
}


def hud_mode_display_label(auth_mode: str) -> str:
    """User-facing mode name (never ``challenge``). CSV/events keep ``challenge``."""
    m = str(auth_mode).strip().lower()
    if m == "passive":
        return "PASSIVE"
    if m == "fixed":
        return "FIXED C1"
    if m == "random":
        return "RANDOM C1"
    if m == "random_voice":
        return "RANDOM C1 + VOICE"
    if m == "voice_only":
        return "VOICE ONLY"
    return "ACTIVE"


_SPEAK_NOW_CUE = 'Speak now'


def _draw_speak_now_overlay(frame: np.ndarray, *, w: int, h: int) -> None:
    """Large centered Speak now cue on the camera frame."""
    import cv2

    text = _SPEAK_NOW_CUE
    font = cv2.FONT_HERSHEY_SIMPLEX
    side_margin = max(16, int(w * 0.06))
    max_text_w = w - 2 * side_margin
    thickness = max(2, int(round(h / 240.0)))
    (_, ref_h), _ = cv2.getTextSize(text, font, 1.0, thickness)
    scale = (h * 0.09 / ref_h) if ref_h > 0 else 1.0
    unit_w = cv2.getTextSize(text, font, scale, thickness)[0][0]
    if unit_w > max_text_w and unit_w > 0:
        scale *= (max_text_w / unit_w) * 0.92
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = (w - text_w) // 2
    y = h // 2 + (text_h - baseline) // 2
    origin = (x, y)
    outline_thickness = thickness + max(3, int(round(scale * 4)))
    cv2.putText(
        frame, text, origin, font, scale, (0, 0, 0),
        outline_thickness, cv2.LINE_AA,
    )
    cv2.putText(
        frame, text, origin, font, scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )


def draw_c2_prompt(frame: np.ndarray, *, sentence: str, message: str, enrollment: bool = False,
                   enrollment_progress: tuple[int, int] | None = None) -> None:
    """C2-only panel, using existing HUD colors/fonts; other screens unchanged."""
    import cv2
    h, w = frame.shape[:2]
    panel_w = min(300, w - 16)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, h - 8), HUD_PANEL, -1)
    cv2.addWeighted(overlay, .78, frame, .22, 0, frame)
    title = 'VOICE ENROLLMENT' if enrollment else 'CHALLENGE 2'
    if enrollment and enrollment_progress:
        current, total = enrollment_progress
        title += f' {current}/{total}'
    cv2.putText(frame, title, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, .65, HUD_CHALLENGE, 2, cv2.LINE_AA)
    show_speak_now_overlay = message == _SPEAK_NOW_CUE
    if not show_speak_now_overlay:
        cv2.putText(frame, message, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, .45, HUD_WHITE, 1, cv2.LINE_AA)
    lines, current = [], ''
    for word in sentence.split():
        candidate = (current + ' ' + word).strip()
        if cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)[0][0] > panel_w - 24 and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (20, 120 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, HUD_WHITE, 1, cv2.LINE_AA)
    if show_speak_now_overlay:
        _draw_speak_now_overlay(frame, w=w, h=h)


def hud_real_person_label(
    *,
    pad_state: str,
    face_decision: str = "",
    face_count: int = 0,
) -> str:
    """PAD-driven live liveness line: YES / NO / UNSURE / -."""
    if face_count == 0 or face_decision in ("NO_FACE", "NO_FRAME", "FACE_TOO_SMALL"):
        return "-"
    ps = (pad_state or "—").strip().upper()
    if ps == "REAL":
        return "YES"
    if ps == "SPOOF":
        return "NO"
    if ps == "UNCERTAIN":
        return "UNSURE"
    if ps in ("INVALID", "ERROR"):
        return "-"
    return "-"


def hud_known_person_label(
    *,
    identity_state: str | None,
    matched_name: str | None = None,
) -> str:
    """Identity line: enrolled name, UNKNOWN, or -."""
    st = (identity_state or "").strip().upper()
    if st == "MATCH":
        if matched_name:
            return matched_name
        return "UNKNOWN"
    if st == "UNCERTAIN":
        return f"{matched_name}? (not sure)" if matched_name else "Not sure"
    if st == "UNKNOWN":
        return "UNKNOWN"
    return "-"


def resolve_hud_identity_state(
    *,
    identity_state: str | None,
    matched_name: str | None,
    live_recognized: bool | None,
    live_matched_name: str | None,
    live_distance: float | None = None,
) -> tuple[str | None, str | None]:
    """Prefer per-frame live identity during collection; else window summary.

    A live match at L2 >= IDENTITY_CONFIDENT_MATCH_L2 is shown as UNCERTAIN so
    the screen agrees with the decision rule.
    """
    if live_recognized is True:
        if live_distance is not None and live_distance >= IDENTITY_CONFIDENT_MATCH_L2:
            return "UNCERTAIN", live_matched_name or matched_name
        return "MATCH", live_matched_name or matched_name
    if live_recognized is False:
        return "UNKNOWN", None
    if identity_state:
        return identity_state, matched_name
    return None, None


def plain_language_reason(
    *,
    reason: str,
    phase: E2EPhase,
    face_decision: str = "",
    face_count: int = 0,
    pad_state: str = "",
    real_person: str = "",
    known_person: str = "",
    gallery_empty: bool = False,
) -> str:
    """Map internal reason codes to one short user-facing line."""
    if real_person == "YES" and known_person == "UNKNOWN":
        return "Real person, not recognized"
    r = (reason or "").lower()
    if r in C2_REASON_MESSAGES:
        return C2_REASON_MESSAGES[r]
    if gallery_empty and "identity_unavailable" in r:
        return HUD_EMPTY_GALLERY_HINT
    if phase == E2EPhase.ACCEPT or r in ("joint_confident_real_and_match",):
        return "Passed"
    if "pad_spoof" in r or pad_state == "SPOOF" or real_person == "NO":
        return "Not a live face"
    if "no_face" in r or face_decision in ("NO_FACE",) or face_count == 0:
        return "No face — please look at the camera"
    if "pad_invalid" in r or pad_state in ("INVALID", "ERROR"):
        return "Not a live face"
    if "unknown_identity" in r:
        return "Face not recognized"
    if "continuity" in r:
        return "Face not recognized"
    if "identity_unavailable" in r:
        return "Face not recognized"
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


def build_hud_time_bar(
    *,
    phase: E2EPhase,
    pad_elapsed_s: float,
    enroll_count: int | None = None,
    enroll_elapsed_s: float | None = None,
    enroll_total_s: float = HUD_ENROLL_TOTAL_S,
) -> tuple[float, str]:
    """
    Progress bar fraction and label for the default HUD.

    Final ACCEPT/DENY: bar **full** (fixed layout, no jump).
    """
    pad_total = float(FROZEN_PAD_WINDOW_S)
    if enroll_count is not None and enroll_elapsed_s is not None:
        total = float(enroll_total_s)
        elapsed = max(0.0, min(total, float(enroll_elapsed_s)))
        frac = elapsed / total if total > 0 else 0.0
        return frac, f"{elapsed:.1f} / {total:.1f} s"
    if phase in (E2EPhase.ACCEPT, E2EPhase.DENY, E2EPhase.CHALLENGE2_BLOCKED):
        return 1.0, f"{pad_total:.1f} / {pad_total:.1f} s"
    if phase in (
        E2EPhase.COLLECTING_PAD,
        E2EPhase.COLLECTING_POST_C1_PAD,
        E2EPhase.RETRY,
    ):
        elapsed = max(0.0, min(pad_total, float(pad_elapsed_s)))
        frac = elapsed / pad_total if pad_total > 0 else 0.0
        return frac, f"{elapsed:.1f} / {pad_total:.1f} s"
    elapsed = 0.0
    return 0.0, f"{elapsed:.1f} / {pad_total:.1f} s"


def draw_hud_progress_bar(
    frame: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    frac: float,
    label: str,
) -> int:
    """Draw thin bar + elapsed text; returns y below the bar block."""
    import cv2

    frac = max(0.0, min(1.0, float(frac)))
    cv2.rectangle(frame, (x, y), (x + width, y + height), HUD_BAR_BG, -1)
    fill = int(width * frac)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + height), HUD_BAR_FG, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), HUD_WHITE, 1)
    ty = y + height + 18
    cv2.putText(
        frame,
        label[:24],
        (x, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        HUD_WHITE,
        1,
        cv2.LINE_AA,
    )
    return ty + 6


@dataclass(frozen=True)
class SimpleHudModel:
    status_word: str
    reason_line: str
    bar_frac: float
    bar_text: str
    real_person: str
    known_person: str
    live_score: str
    identity_distance: str
    time_to_decision_s: str
    mode_label: str
    title_color: tuple[int, int, int]


def build_simple_hud_model(
    *,
    phase: E2EPhase,
    last_reason: str,
    auth_mode: str,
    pad_elapsed_s: float,
    pad_remain_s: float,
    live_fasnet_real: float | None,
    live_distance: float | None,
    live_recognized: bool | None,
    identity_state: str | None,
    matched_name: str | None,
    live_matched_name: str | None,
    face_decision: str,
    face_count: int,
    pad_state: str,
    challenge1_note: str = "",
    enroll_count: int | None = None,
    enroll_target: int | None = None,
    enroll_elapsed_s: float | None = None,
    gallery_empty: bool = False,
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

    id_st, id_name = resolve_hud_identity_state(
        identity_state=identity_state,
        matched_name=matched_name,
        live_recognized=live_recognized,
        live_matched_name=live_matched_name,
        live_distance=live_distance,
    )
    real_l = hud_real_person_label(
        pad_state=pad_state,
        face_decision=face_decision,
        face_count=face_count,
    )
    known_l = hud_known_person_label(identity_state=id_st, matched_name=id_name)

    if gallery_empty and enroll_count is None:
        reason = HUD_EMPTY_GALLERY_HINT
    elif phase in (E2EPhase.AWAITING_CHALLENGE1, E2EPhase.CHALLENGE1_RUNNING):
        reason = challenge1_note or "Follow the spoken direction"
    else:
        reason = plain_language_reason(
            reason=last_reason,
            phase=phase,
            face_decision=face_decision,
            face_count=face_count,
            pad_state=pad_state,
            real_person=real_l,
            known_person=known_l,
            gallery_empty=gallery_empty,
        )

    live_s = f"{live_fasnet_real:.2f}" if live_fasnet_real is not None else "—"
    if live_distance is not None:
        id_dist = f"{live_distance:.1f}"
    else:
        id_dist = "—"

    if phase in (E2EPhase.ACCEPT, E2EPhase.DENY, E2EPhase.CHALLENGE2_BLOCKED):
        t_dec = "0"
    else:
        t_dec = f"{max(0.0, pad_remain_s):.0f}"

    bar_frac, bar_text = build_hud_time_bar(
        phase=phase,
        pad_elapsed_s=pad_elapsed_s,
        enroll_count=enroll_count,
        enroll_elapsed_s=enroll_elapsed_s,
    )

    return SimpleHudModel(
        status_word=status,
        reason_line=reason,
        bar_frac=bar_frac,
        bar_text=bar_text,
        real_person=real_l,
        known_person=known_l,
        live_score=live_s,
        identity_distance=id_dist,
        time_to_decision_s=t_dec,
        mode_label=hud_mode_display_label(auth_mode),
        title_color=color,
    )


def draw_simple_hud_panel(
    frame: np.ndarray,
    model: SimpleHudModel,
    *,
    panel_w: int = 300,
    rule_verdicts: tuple[tuple[str, str], ...] = (),
) -> None:
    """Draw compact left panel on frame (mutates frame).

    ``rule_verdicts``: shadow-mode (name, verdict) pairs, e.g. (("B2", "ACCEPT"), ("S2+", "DENY")).
    """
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
    y += 4
    y = draw_hud_progress_bar(
        frame,
        x=x0 + 12,
        y=y,
        width=panel_w - 24,
        height=8,
        frac=model.bar_frac,
        label=model.bar_text,
    )
    y += 4
    y = put(f"Real person: {model.real_person}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Known person: {model.known_person}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Live score: {model.live_score}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Identity distance: {model.identity_distance}", y, HUD_WHITE, 0.44, 1)
    y = put(f"Time to decision: {model.time_to_decision_s}s", y, HUD_WHITE, 0.44, 1)
    y = put(f"Mode: {model.mode_label}", y, HUD_WHITE, 0.44, 1)
    for name, verdict in rule_verdicts:
        v = verdict or "..."
        color = HUD_ACCEPT if v == "ACCEPT" else HUD_DENY if v == "DENY" else HUD_WHITE
        y = put(f"{name}: {v}", y, color, 0.6, 2)
    put("Q/R  D=details", h - 18, HUD_WHITE, 0.38, 1)


def pad_backend_hud_lines(backend, median, n, threshold, verdict):
    if backend == 'hypoc':
        value = f'{median:.3f}' if median is not None else '-'
        return (f'PAD backend: hypoc  verdict={verdict}',
                f'Hyp-OC median={value}  scores={n}',
                f'Hyp-OC REAL >= {threshold:.3f}')
    return ('PAD backend: fasnet',)
