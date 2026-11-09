"""Canonical robot voice phrase catalog (source for ROBOT_VOICE_SCRIPT.md)."""

from __future__ import annotations

from dataclasses import dataclass

from challenge1_pose import HeadDirection
from live_enrollment import (
    ENROLL_PHRASE_CENTER,
    ENROLL_PHRASE_FACE_CAMERA,
    ENROLL_PHRASE_KEEP_IN_VIEW,
    ENROLL_PHRASE_MOVE_CLOSER,
    ENROLL_PHRASE_ONE_PERSON,
    ENROLL_PHRASE_START,
    ENROLL_PHRASE_TRY_AGAIN,
    ENROLL_PHRASE_TURN_LEFT,
    ENROLL_PHRASE_TURN_RIGHT,
)
from robot_voice import (
    PHRASE_ACCESS_DENIED,
    PHRASE_ATTEMPT_START,
    PHRASE_CANNOT_SEE,
    PHRASE_EMPTY_GALLERY,
    PHRASE_RECENTER,
    PHRASE_RETRY,
    enroll_success_phrase,
)


@dataclass(frozen=True)
class VoiceCatalogEntry:
    phrase: str
    trigger: str
    minimal: bool
    full: bool
    mode: str
    attempt_order: str


def _deny_full_variants() -> list[tuple[str, str]]:
    return [
        ("Access denied. I do not recognise you.", "Final DENY (deny_kind=unknown_identity)"),
        ("Access denied. This does not look like a live face.", "Final DENY (deny_kind=spoof)"),
        ("I cannot see a face.", "Final DENY (deny_kind=no_face)"),
        ("Access denied.", "Final DENY (deny_kind=uncertain or challenge_fail)"),
    ]


def build_voice_catalog() -> tuple[VoiceCatalogEntry, ...]:
    accept_tpl = "Access granted. Welcome, <name>."
    enroll_ok_tpl = enroll_success_phrase("<name>")
    entries: list[VoiceCatalogEntry] = [
        VoiceCatalogEntry(
            PHRASE_ATTEMPT_START,
            "AttemptTelemetry.start (new attempt_id, once per attempt)",
            True,
            True,
            "challenge, passive",
            "1",
        ),
        VoiceCatalogEntry(
            PHRASE_RETRY,
            "PAD route decision=RETRY",
            True,
            True,
            "challenge, passive",
            "—",
        ),
        VoiceCatalogEntry(
            PHRASE_RECENTER,
            "speak_instruction('Face the camera') during post-C1 or unsupported-pose recenter",
            True,
            True,
            "challenge",
            "—",
        ),
        VoiceCatalogEntry(
            accept_tpl,
            "Final ACCEPT (matched identity spoken via speech_display_name)",
            True,
            True,
            "challenge, passive",
            "last",
        ),
        VoiceCatalogEntry(
            PHRASE_ACCESS_DENIED,
            "Final DENY minimal (spoof, unknown, challenge fail, uncertain, generic)",
            True,
            False,
            "challenge, passive",
            "last",
        ),
        VoiceCatalogEntry(
            PHRASE_CANNOT_SEE,
            "Final DENY minimal (no_face or pad_n_valid==0)",
            True,
            False,
            "challenge, passive",
            "last",
        ),
        VoiceCatalogEntry(
            PHRASE_EMPTY_GALLERY,
            "Final DENY minimal (empty gallery + identity_unavailable)",
            True,
            False,
            "challenge, passive",
            "last",
        ),
    ]
    for phrase, trig in _deny_full_variants():
        entries.append(
            VoiceCatalogEntry(
                phrase,
                trig,
                False,
                True,
                "challenge, passive",
                "last",
            )
        )
    for direction in (
        HeadDirection.LOOK_LEFT,
        HeadDirection.LOOK_RIGHT,
    ):
        entries.append(
            VoiceCatalogEntry(
                direction.spoken,
                f"Challenge 1 prompt ({direction.value}), blocking before move window",
                True,
                True,
                "challenge",
                "after uncertain+match, per C1 step",
            )
        )
    enroll_map = (
        (ENROLL_PHRASE_START, "Live enroll timeline t=0", "1"),
        (ENROLL_PHRASE_TURN_LEFT, "Live enroll timeline t=5s", "2"),
        (ENROLL_PHRASE_TURN_RIGHT, "Live enroll timeline t=10s", "3"),
        (ENROLL_PHRASE_CENTER, "Live enroll timeline t=15s", "4"),
        (ENROLL_PHRASE_MOVE_CLOSER, "Enroll stall / failure guidance", "—"),
        (ENROLL_PHRASE_ONE_PERSON, "Enroll failure (multi-face)", "—"),
        (ENROLL_PHRASE_FACE_CAMERA, "Enroll failure (no face)", "—"),
        (ENROLL_PHRASE_KEEP_IN_VIEW, "Enroll stall guidance", "—"),
        (ENROLL_PHRASE_TRY_AGAIN, "After enroll failure reason", "—"),
        (enroll_ok_tpl, "Enroll success (replaces ENROLL_PHRASE_SUCCESS)", "last"),
    )
    for phrase, trig, order in enroll_map:
        entries.append(
            VoiceCatalogEntry(
                phrase,
                f"Press E live enroll: {trig}",
                True,
                True,
                "enroll",
                order,
            )
        )
    return tuple(entries)


def catalog_phrases_unique() -> frozenset[str]:
    return frozenset(e.phrase for e in build_voice_catalog())


def render_robot_voice_script_md() -> str:
    lines = [
        "# Yanshee robot voice script",
        "",
        "Generated from `robot_voice_catalog.py` (constants in `robot_voice.py`,",
        "`live_enrollment.py`, `challenge1_pose.py`). Laptop TTS is muted when",
        "`--robot-voice` is on.",
        "",
        "## Phrase table",
        "",
        "| Order | Phrase | Trigger | Minimal | Full | Mode |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for e in build_voice_catalog():
        lines.append(
            f"| {e.attempt_order} | {e.phrase} | {e.trigger} | "
            f"{'yes' if e.minimal else 'no'} | {'yes' if e.full else 'no'} | {e.mode} |"
        )
    lines.extend(
        [
            "",
            "## Typical challenge attempt order",
            "",
            "1. Neck center (silent, `--camera robot` only, once per attempt).",
            "2. Please look at the camera.",
            "3. PAD collection / routing (silent).",
            "4. On RETRY: Please look at the camera.",
            "5. On UNCERTAIN+MATCH: Challenge 1 — Look left / Look right (per `--c1-steps`).",
            "6. Optional recenter: I cannot see you clearly…",
            "7. Final ACCEPT or DENY phrase (once per attempt).",
            "",
            "Passive mode skips step 5. Enrollment (E key) uses the enroll phrases only.",
        ]
    )
    return "\n".join(lines) + "\n"
