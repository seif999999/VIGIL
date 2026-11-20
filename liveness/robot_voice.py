"""Decision / attempt phrases for Yanshee TTS (hooks alongside Webots telemetry)."""

from __future__ import annotations

from typing import Any, Callable

from attempt_logger import (
    DENY_CHALLENGE_FAIL,
    DENY_NO_FACE,
    DENY_OTHER,
    DENY_SPOOF,
    DENY_UNCERTAIN,
    DENY_UNKNOWN_IDENTITY,
    classify_deny_kind,
)
from live_enrollment import (
    ENROLL_PHRASE_CENTER,
    ENROLL_PHRASE_FACE_CAMERA,
    ENROLL_PHRASE_KEEP_IN_VIEW,
    ENROLL_PHRASE_MOVE_CLOSER,
    ENROLL_PHRASE_ONE_PERSON,
    ENROLL_PHRASE_START,
    ENROLL_PHRASE_SUCCESS,
    ENROLL_PHRASE_TRY_AGAIN,
    ENROLL_PHRASE_TURN_LEFT,
    ENROLL_PHRASE_TURN_RIGHT,
)
from robot_tts import RobotTtsWorker
from yanshee_http import speech_display_name

PHRASE_ATTEMPT_START = "Please look at the camera."
PHRASE_RETRY = "Please look at the camera."
PHRASE_RECENTER = (
    "I cannot see you clearly. Please look straight at the camera."
)
PHRASE_ACCESS_DENIED = "Access denied."
PHRASE_CANNOT_SEE = "I cannot see a face, please look at the camera"
PHRASE_EMPTY_GALLERY = (
    "No one is registered yet. Please press E to register."
)


def enroll_success_phrase(identity: str) -> str:
    _ = identity  # no names/ids spoken (Seif, 2026-11-10)
    return "You are registered. Welcome."


def map_enrollment_phrase(text: str, *, identity: str = "") -> str:
    if identity and (
        text == ENROLL_PHRASE_SUCCESS
        or (text.startswith("You are registered") and "{name}" not in text)
    ):
        return enroll_success_phrase(identity)
    if identity and "{name}" in text:
        return text.format(name=speech_display_name(identity))
    return text


def deny_phrase(
    *,
    detail: str,
    deny_kind: str,
    reason: str,
    gallery_empty: bool = False,
    pad_n_valid: int = 0,
) -> str:
    r = (reason or "").lower()
    if gallery_empty and "identity_unavailable" in r:
        return PHRASE_EMPTY_GALLERY
    if "no_face" in r or (pad_n_valid == 0 and "identity_unavailable" not in r):
        if deny_kind in (DENY_NO_FACE, DENY_OTHER) or "no_face" in r:
            if detail == "full" and "no_face" in r and deny_kind == DENY_NO_FACE:
                return "I cannot see a face."
            return PHRASE_CANNOT_SEE
    if detail == "full":
        if deny_kind == DENY_UNKNOWN_IDENTITY:
            return "Access denied. I do not recognise you."
        if deny_kind == DENY_SPOOF:
            return "Access denied. This does not look like a live face."
        if deny_kind == DENY_NO_FACE:
            return "I cannot see a face."
        if deny_kind == DENY_UNCERTAIN:
            return "Access denied."
        if deny_kind == DENY_CHALLENGE_FAIL:
            return "Access denied."
        return PHRASE_ACCESS_DENIED
    if deny_kind in (
        DENY_SPOOF,
        DENY_UNKNOWN_IDENTITY,
        DENY_CHALLENGE_FAIL,
        DENY_UNCERTAIN,
    ):
        return PHRASE_ACCESS_DENIED
    if deny_kind == DENY_NO_FACE:
        return PHRASE_CANNOT_SEE
    return PHRASE_ACCESS_DENIED


class LaptopTtsWorker:
    """Laptop stand-in for ``RobotTtsWorker`` so webcam mode speaks the same
    decision / attempt phrases as the robot (laptop = robot simulation)."""

    def __init__(self, speak_fn: Callable[..., None] | None = None) -> None:
        if speak_fn is None:
            from challenge1_tts import speak_laptop_only

            speak_fn = speak_laptop_only
        self._speak_fn = speak_fn

    def set_attempt_id(self, attempt_id: str | None) -> None:
        _ = attempt_id

    def speak(
        self, text: str, *, blocking: bool = False, attempt_id: str | None = None
    ) -> None:
        _ = attempt_id
        if text:
            self._speak_fn(text, blocking=blocking)

    def shutdown(self, **_: Any) -> None:
        return None


class RobotVoiceController:
    """Consumes the same lifecycle points as ``AttemptTelemetry``."""

    def __init__(
        self,
        worker: RobotTtsWorker | LaptopTtsWorker,
        *,
        detail: str = "minimal",
        enroll_identity: str = "",
    ) -> None:
        self._worker = worker
        self._detail = detail if detail in ("minimal", "full") else "minimal"
        self._enroll_identity = enroll_identity
        self._gallery_empty = False
        self._spoken_final: set[tuple[str, str]] = set()
        self._attempt_start_spoken: set[str] = set()

    def set_gallery_empty(self, empty: bool) -> None:
        self._gallery_empty = bool(empty)

    def set_enroll_identity(self, identity: str) -> None:
        self._enroll_identity = identity

    def user_speak(self, text: str, *, blocking: bool = False, attempt_id: str | None = None) -> None:
        """All challenge / enrollment phrases go through here when robot voice is ON."""
        mapped = map_enrollment_phrase(text, identity=self._enroll_identity)
        if text.strip() == "Face the camera":
            mapped = PHRASE_RECENTER
        self._worker.speak(mapped, blocking=blocking, attempt_id=attempt_id)

    def on_attempt_start(self, attempt: Any) -> None:
        aid = str(getattr(attempt, "attempt_id", ""))
        self._worker.set_attempt_id(aid)
        if aid in self._attempt_start_spoken:
            return
        self._attempt_start_spoken.add(aid)
        self._worker.speak(PHRASE_ATTEMPT_START, blocking=False, attempt_id=aid)

    def on_attempt_abandon(self, attempt: Any) -> None:
        _ = attempt

    def on_route(self, attempt: Any, route: Any) -> None:
        decision = getattr(getattr(route, "decision", None), "value", route.decision)
        decision = str(decision or "")
        if decision == "RETRY":
            aid = str(getattr(attempt, "attempt_id", ""))
            self._worker.speak(PHRASE_RETRY, blocking=False, attempt_id=aid)

    def on_final(self, attempt: Any, final_decision: str, reason: str) -> None:
        aid = str(getattr(attempt, "attempt_id", ""))
        key = (aid, final_decision.upper())
        if key in self._spoken_final:
            return
        self._spoken_final.add(key)
        fd = (final_decision or "").upper()
        if fd == "ACCEPT":
            phrase = "Access granted. Welcome."
            self._worker.speak(phrase, blocking=False, attempt_id=aid)
            return
        if fd in ("DENY", "CHALLENGE2_UNAVAILABLE"):
            dk = classify_deny_kind(fd, reason)
            phrase = deny_phrase(
                detail=self._detail,
                deny_kind=dk,
                reason=reason,
                gallery_empty=self._gallery_empty,
                pad_n_valid=int(getattr(attempt, "pad_n_valid", 0) or 0),
            )
            self._worker.speak(phrase, blocking=False, attempt_id=aid)

    def shutdown(self) -> None:
        self._worker.shutdown()


# Phrases enrollment tests may reference
ENROLLMENT_GUIDANCE_PHRASES = (
    ENROLL_PHRASE_START,
    ENROLL_PHRASE_TURN_LEFT,
    ENROLL_PHRASE_TURN_RIGHT,
    ENROLL_PHRASE_CENTER,
    ENROLL_PHRASE_MOVE_CLOSER,
    ENROLL_PHRASE_ONE_PERSON,
    ENROLL_PHRASE_FACE_CAMERA,
    ENROLL_PHRASE_KEEP_IN_VIEW,
    ENROLL_PHRASE_TRY_AGAIN,
)
