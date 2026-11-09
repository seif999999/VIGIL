"""Cooperative session shutdown, stack diagnostics, and Windows console hooks."""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO

from live_runtime import InterruptFlag, QUIT_KEY_CODES

STACK_DUMP_PATH = Path(__file__).resolve().parent / "data" / "shutdown_stacks.txt"
CRASH_TRACE_PATH = Path(__file__).resolve().parent / "data" / "crash_trace.txt"
ROBOT_STEP_BUDGET_S = 1.5
WATCHDOG_EXIT_S = 3.0
CONSOLE_CLOSE_BUDGET_S = 2.0

_CRASH_TRACE_FILE: TextIO | None = None
_WINDOWS_CTRL_HANDLER_REF: Any = None
_WINDOWS_CTRL_SHUTDOWN: Any = None
_OPENCV_UI_CLOSED = False


def _utc_ts() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def install_crash_trace_logging() -> None:
    """Enable faulthandler to crash_trace.txt and stderr (all threads)."""
    global _CRASH_TRACE_FILE
    CRASH_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if _CRASH_TRACE_FILE is None:
        _CRASH_TRACE_FILE = open(CRASH_TRACE_PATH, "a", encoding="utf-8", buffering=1)
        try:
            _CRASH_TRACE_FILE.write(f"\n# crash trace session start {_utc_ts()}\n")
            _CRASH_TRACE_FILE.flush()
        except OSError:
            pass
    try:
        faulthandler.enable(file=_CRASH_TRACE_FILE, all_threads=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
    except Exception:  # noqa: BLE001
        pass


def install_stack_diagnostics(
    interrupt: InterruptFlag,
    *,
    path: Path | None = None,
) -> None:
    """On first SIGINT/SIGBREAK, dump all thread stacks then set interrupt."""
    target = path or STACK_DUMP_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    dumped = False

    def _dump_once(signum: int, frame: Any) -> None:  # noqa: ARG001
        nonlocal dumped
        interrupt._last_signum = int(signum)
        if interrupt.is_set:
            print("[SHUTDOWN] second signal — immediate exit", file=sys.stderr)
            os._exit(130)
        interrupt.set()
        if not dumped:
            dumped = True
            try:
                with open(target, "w", encoding="utf-8") as fh:
                    fh.write(f"# shutdown stack dump {_utc_ts()} signal={signum}\n")
                    faulthandler.dump_traceback(file=fh, all_threads=True)
                print(f"[SHUTDOWN] stack dump -> {target}", file=sys.stderr)
            except OSError as exc:
                print(f"[WARN] stack dump failed: {exc}", file=sys.stderr)
            if _CRASH_TRACE_FILE is not None:
                try:
                    _CRASH_TRACE_FILE.write(
                        f"\n# interrupt stack dump {_utc_ts()} signal={signum}\n"
                    )
                    faulthandler.dump_traceback(file=_CRASH_TRACE_FILE, all_threads=True)
                    _CRASH_TRACE_FILE.flush()
                except OSError:
                    pass

    try:
        signal = __import__("signal")
        signal.signal(signal.SIGINT, _dump_once)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _dump_once)  # type: ignore[attr-defined]
    except (ValueError, OSError):
        pass


def mark_opencv_ui_closed() -> None:
    global _OPENCV_UI_CLOSED
    _OPENCV_UI_CLOSED = True


def opencv_ui_is_closed() -> bool:
    return _OPENCV_UI_CLOSED


def destroy_opencv_windows() -> None:
    """Destroy HighGUI windows once display workers have stopped."""
    mark_opencv_ui_closed()
    try:
        import cv2

        cv2.destroyAllWindows()
    except Exception:  # noqa: BLE001
        pass


def interruptible_sleep(
    seconds: float,
    stop: threading.Event | None,
    *,
    chunk_s: float = 0.2,
) -> bool:
    """Sleep up to ``seconds``; return True if ``stop`` was set."""
    if seconds <= 0:
        return bool(stop and stop.is_set())
    if stop is None:
        time.sleep(seconds)
        return False
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if stop.wait(timeout=min(chunk_s, max(0.01, deadline - time.monotonic()))):
            return True
    return stop.is_set()


@dataclass
class SessionShutdown:
    interrupt: InterruptFlag
    stop_event: threading.Event = field(init=False)
    _watchdog_started: bool = False
    _second_signal: bool = False
    _shutdown_ran: bool = False
    _reason: str = ""
    _cleanups: list[tuple[str, Callable[[], None]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stop_event = self.interrupt._event

    def request_stop(self, reason: str) -> None:
        if self.stop_event.is_set():
            return
        self._reason = reason
        self.interrupt.set()
        self._arm_watchdog()

    def register(self, name: str, fn: Callable[[], None]) -> None:
        self._cleanups.append((name, fn))

    def _arm_watchdog(self) -> None:
        if self._watchdog_started:
            return
        self._watchdog_started = True

        def _watch() -> None:
            time.sleep(WATCHDOG_EXIT_S)
            if not self._shutdown_ran:
                print(
                    f"[SHUTDOWN] watchdog os._exit(130) after {WATCHDOG_EXIT_S}s "
                    f"reason={self._reason!r}",
                    file=sys.stderr,
                )
                os._exit(130)

        threading.Thread(target=_watch, name="shutdown-watchdog", daemon=True).start()

    def install_windows_console_handler(self) -> bool:
        return _install_windows_console_handler(self)

    def run_shutdown(self, budget_s: float = ROBOT_STEP_BUDGET_S) -> None:
        if self._shutdown_ran:
            return
        self._shutdown_ran = True
        t0 = time.perf_counter()
        reason = self._reason or self.interrupt.signal_reason()
        print(f"[SHUTDOWN] reason={reason} begin {_utc_ts()}", file=sys.stderr)
        deadline = time.monotonic() + budget_s * max(1, len(self._cleanups) or 1)
        closed: list[str] = []
        for name, fn in reversed(self._cleanups):
            if time.monotonic() > deadline:
                print(f"[SHUTDOWN] budget exhausted; skipped {name}", file=sys.stderr)
                break
            try:
                fn()
                closed.append(name)
            except Exception as exc:  # noqa: BLE001
                print(f"[SHUTDOWN] {name} error: {exc}", file=sys.stderr)
        elapsed = time.perf_counter() - t0
        print(
            f"[SHUTDOWN] closed={closed} exit_time={_utc_ts()} "
            f"elapsed_s={elapsed:.2f}",
            file=sys.stderr,
        )

    def key_requests_quit(self, key: int) -> bool:
        if key in QUIT_KEY_CODES:
            self.request_stop("key_quit")
            return True
        return False

    def window_closed_requests_quit(self, window: str, closed: bool) -> bool:
        if closed:
            self.request_stop(f"window_closed:{window}")
            return True
        return False


def _install_windows_console_handler(shutdown: SessionShutdown) -> bool:
    """Install SetConsoleCtrlHandler; keep callback reference at module scope."""
    global _WINDOWS_CTRL_HANDLER_REF, _WINDOWS_CTRL_SHUTDOWN
    if sys.platform != "win32":
        return False
    _WINDOWS_CTRL_SHUTDOWN = shutdown
    try:
        import ctypes
        from ctypes import wintypes

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        def _handler(ctrl_type: int) -> bool:
            s = _WINDOWS_CTRL_SHUTDOWN
            if s is None:
                return True
            names = {
                0: "CTRL_C",
                1: "CTRL_BREAK",
                2: "CTRL_CLOSE",
                5: "CTRL_LOGOFF",
                6: "CTRL_SHUTDOWN",
            }
            s.request_stop(f"console:{names.get(ctrl_type, ctrl_type)}")
            if ctrl_type == 2:
                threading.Thread(
                    target=lambda: s.run_shutdown(CONSOLE_CLOSE_BUDGET_S),
                    name="console-close-shutdown",
                    daemon=True,
                ).start()
            return True

        _WINDOWS_CTRL_HANDLER_REF = _handler
        return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(_handler, True))
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] SetConsoleCtrlHandler failed: {exc}", file=sys.stderr)
        return False


def windows_console_handler_installed() -> bool:
    return _WINDOWS_CTRL_HANDLER_REF is not None
