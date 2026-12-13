"""Offline spoken Challenge 1 instructions (no cloud, no ASR).

Uses one in-process laptop speech engine for the whole session (SAPI via
``win32com`` when available, else a single ``pyttsx3`` instance on a worker
thread). Always fail soft — HUD text remains authoritative.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

_prewarm_started = False
_prewarm_lock = threading.Lock()
_robot_speak: Callable[..., None] | None = None
_mute_laptop_tts = False
_tts_profiler: Callable[[float, float], None] | None = None
LAPTOP_TTS_MAX_QUEUE_WAIT_S = 1.5


def set_tts_profiler(cb: Callable[[float, float], None] | None) -> None:
    """``cb(start_ms, total_ms)`` per spoken laptop phrase when --profile is on."""
    global _tts_profiler
    _tts_profiler = cb


def laptop_tts_engine_name() -> str:
    return _LaptopSpeech.get().engine_name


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


class _LaptopSpeech:
    """Single worker thread; phrases never overlap."""

    _instance: _LaptopSpeech | None = None
    _inst_lock = threading.Lock()

    @classmethod
    def get(cls) -> _LaptopSpeech:
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[str, threading.Event | None, float]] = queue.Queue()
        self._ready = threading.Event()
        self._engine_name = "pending"
        self._stop = threading.Event()
        self._purge = threading.Event()
        self._speaking = False
        self._thread = threading.Thread(
            target=self._worker, name="laptop-tts", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)

    @property
    def engine_name(self) -> str:
        return str(self._engine_name)

    def _init_engine(self) -> tuple[Any, str]:
        try:
            import win32com.client  # type: ignore

            voice = win32com.client.Dispatch("SAPI.SpVoice")
            return voice, "sapi_win32com"
        except Exception:  # noqa: BLE001
            pass
        try:
            import pyttsx3  # type: ignore

            eng = pyttsx3.init()
            return eng, "pyttsx3"
        except Exception:  # noqa: BLE001
            return None, "none"

    def _speak_on_engine(self, engine: Any, name: str, text: str) -> None:
        if engine is None:
            return
        if name == "sapi_win32com":
            engine.Speak(text, 1)  # SVSFlagsAsync
            while not self._stop.is_set():
                if self._purge.is_set():
                    engine.Speak("", 3)  # async | purge-before-speak
                    break
                if engine.WaitUntilDone(50):
                    break
            return
        if name == "pyttsx3":
            engine.say(text)
            engine.runAndWait()
            return

    def _worker(self) -> None:
        pythoncom: Any = None
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
        except ImportError:
            pythoncom = None
        except Exception:  # noqa: BLE001
            pythoncom = None
        try:
            engine, name = self._init_engine()
            self._engine_name = name
            self._ready.set()
            self._run_loop(engine, name)
        finally:
            self._ready.set()
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def _run_loop(self, engine: Any, name: str) -> None:
        while not self._stop.is_set():
            try:
                text, done, enqueued_at = self._q.get(timeout=0.05)
            except queue.Empty:
                self._purge.clear()
                continue
            start_ms = (time.perf_counter() - enqueued_at) * 1000.0
            if done is None and (start_ms / 1000.0) > LAPTOP_TTS_MAX_QUEUE_WAIT_S:
                self._q.task_done()
                continue
            self._purge.clear()
            self._speaking = True
            t0 = time.perf_counter()
            try:
                self._speak_on_engine(engine, name, text)
            except Exception:  # noqa: BLE001
                pass
            self._speaking = False
            total_ms = (time.perf_counter() - t0) * 1000.0
            if _tts_profiler is not None and text.strip():
                try:
                    _tts_profiler(start_ms, total_ms)
                except Exception:  # noqa: BLE001
                    pass
            if done is not None:
                done.set()
            self._q.task_done()

    def speak(self, text: str, *, blocking: bool) -> None:
        if not text:
            return
        enqueued_at = time.perf_counter()
        if blocking:
            done = threading.Event()
            self._q.put((text, done, enqueued_at))
            done.wait(timeout=120.0)
            return
        self._q.put((text, None, enqueued_at))

    def purge(self) -> None:
        """Drain queued items (releasing blocking waiters) and stop current speech."""
        while True:
            try:
                _text, done, _t = self._q.get_nowait()
            except queue.Empty:
                break
            if done is not None:
                done.set()
            self._q.task_done()
        if self._speaking:
            self._purge.set()

    def idle(self) -> bool:
        return self._q.empty() and not self._speaking

    def warmup(self) -> None:
        self.speak(" ", blocking=True)

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def prewarm_tts(*, background: bool = True) -> None:
    """Start the laptop engine and warm it so the first phrase is not delayed."""
    global _prewarm_started
    with _prewarm_lock:
        if _prewarm_started:
            return
        _prewarm_started = True

    def _run() -> None:
        if _robot_speak is not None and _mute_laptop_tts:
            _robot_speak(" ", blocking=True)
        else:
            _LaptopSpeech.get().warmup()

    if background:
        threading.Thread(
            target=_run, name="challenge1-tts-prewarm", daemon=True
        ).start()
    else:
        _run()


def speak_laptop_only(text: str, *, blocking: bool = False) -> None:
    """Laptop TTS only (robot fallback path)."""
    _LaptopSpeech.get().speak(text, blocking=blocking)


def purge_laptop_speech() -> None:
    """Drop queued laptop phrases and stop the current one (no-op if never started)."""
    with _LaptopSpeech._inst_lock:
        inst = _LaptopSpeech._instance
    if inst is not None:
        inst.purge()


def laptop_speech_idle() -> bool:
    with _LaptopSpeech._inst_lock:
        inst = _LaptopSpeech._instance
    return True if inst is None else inst.idle()


def speak_instruction(
    text: str, *, blocking: bool = False, interrupt: bool = False
) -> None:
    """Speak text offline. Non-blocking by default so the UI stays responsive."""
    if _robot_speak is not None and _mute_laptop_tts:
        _robot_speak(text, blocking=blocking)
        return
    if interrupt:
        purge_laptop_speech()
    speak_laptop_only(text, blocking=blocking)


def make_async_speaker() -> Callable[[str], None]:
    return lambda text: speak_instruction(text, blocking=False)
