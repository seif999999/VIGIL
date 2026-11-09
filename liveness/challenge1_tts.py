"""Offline spoken Challenge 1 instructions (no cloud, no ASR).

Preferred: Windows SAPI via PowerShell System.Speech (no extra pip deps).
Optional: pyttsx3 if installed. Always fail soft — HUD text remains authoritative.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from typing import Callable

_prewarm_started = False
_prewarm_lock = threading.Lock()
_robot_speak: Callable[..., None] | None = None
_mute_laptop_tts = False


def set_robot_speech_backend(
    speak: Callable[..., None] | None,
    *,
    mute_laptop: bool = True,
) -> None:
    """Route ``speak_instruction`` through the robot when ``mute_laptop`` is set."""
    global _robot_speak, _mute_laptop_tts
    _robot_speak = speak
    _mute_laptop_tts = bool(mute_laptop) and speak is not None


def clear_robot_speech_backend() -> None:
    set_robot_speech_backend(None, mute_laptop=False)


def prewarm_tts(*, background: bool = True) -> None:
    """Load SAPI / pyttsx3 once so the first user-facing phrase is not delayed."""
    global _prewarm_started
    with _prewarm_lock:
        if _prewarm_started:
            return
        _prewarm_started = True

    def _run() -> None:
        if _robot_speak is not None and _mute_laptop_tts:
            _robot_speak(" ", blocking=True)
        else:
            speak_laptop_only(" ", blocking=True)

    if background:
        threading.Thread(target=_run, name="challenge1-tts-prewarm", daemon=True).start()
    else:
        _run()


def _speak_powershell(text: str) -> bool:
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return False
    # Escape single quotes for PowerShell single-quoted string
    safe = text.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Speak('{safe}')"
    )
    try:
        subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script],
            check=False,
            capture_output=True,
            timeout=15,
        )
        return True
    except (OSError, subprocess.TimeoutExpired):
        return False


def _speak_pyttsx3(text: str) -> bool:
    try:
        import pyttsx3  # type: ignore
    except ImportError:
        return False
    try:
        eng = pyttsx3.init()
        eng.say(text)
        eng.runAndWait()
        return True
    except Exception:  # noqa: BLE001
        return False


def speak_laptop_only(text: str, *, blocking: bool = False) -> None:
    """Laptop TTS only (robot fallback path)."""

    def _run() -> None:
        if _speak_powershell(text):
            return
        _speak_pyttsx3(text)

    if blocking:
        _run()
    else:
        threading.Thread(target=_run, name="challenge1-tts", daemon=True).start()


def speak_instruction(text: str, *, blocking: bool = False) -> None:
    """Speak text offline. Non-blocking by default so the UI stays responsive."""
    if _robot_speak is not None and _mute_laptop_tts:
        _robot_speak(text, blocking=blocking)
        return
    speak_laptop_only(text, blocking=blocking)


def make_async_speaker() -> Callable[[str], None]:
    return lambda text: speak_instruction(text, blocking=False)
