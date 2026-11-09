"""Sequential Yanshee TTS worker (one phrase at a time, timestamp polling)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

from session_shutdown import ROBOT_STEP_BUDGET_S
from yanshee_http import (
    TTS_IDLE_TIMEOUT_S,
    TTS_POLL_INTERVAL_S,
    TtsFormat,
    YansheeHttpClient,
    detect_tts_format,
    wait_tts_idle,
)

_log = logging.getLogger(__name__)


@dataclass
class _SpeechJob:
    text: str
    blocking: bool
    attempt_id: str | None
    done: threading.Event | None
    stale: Callable[[], bool] | None


class RobotTtsWorker:
    def __init__(
        self,
        robot_ip: str,
        *,
        laptop_fallback: Callable[[str, bool], None],
        allow_laptop_fallback: bool = True,
        profiler_stage: Callable[[str], Any] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._client = YansheeHttpClient(robot_ip)
        self._session_stop = stop_event
        self._laptop = laptop_fallback
        self._allow_laptop_fallback = bool(allow_laptop_fallback)
        self._profiler_stage = profiler_stage
        self._fmt: TtsFormat | None = None
        self._timestamp = int(time.time() * 1000)
        self._ts_lock = threading.Lock()
        self._q: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._stop = threading.Event()
        self._current_attempt: str | None = None
        self._pending_ts: int | None = None
        self._reachable = False
        self._thread = threading.Thread(target=self._run, name="robot-tts", daemon=True)
        self._thread.start()

    @property
    def tts_format(self) -> str:
        return self._fmt or "unknown"

    @property
    def reachable(self) -> bool:
        return self._reachable

    def set_attempt_id(self, attempt_id: str | None) -> None:
        self._current_attempt = attempt_id

    def startup(self) -> bool:
        ok, battery_detail = self._client.verify_battery_reachable()
        if not ok:
            print(
                "[WARN] Robot TTS unreachable at startup; "
                f"{battery_detail}; "
                f"laptop fallback "
                f"{'enabled' if self._allow_laptop_fallback else 'disabled'}",
                file=__import__("sys").stderr,
            )
            self._fmt = None
            self._reachable = False
            return False
        self._fmt = detect_tts_format(self._client)
        self._reachable = self._fmt is not None
        if self._reachable:
            print(f"[INFO] Robot TTS format={self._fmt}", file=__import__("sys").stderr)
        else:
            print(
                "[WARN] Robot TTS format probe failed; "
                f"laptop fallback "
                f"{'enabled' if self._allow_laptop_fallback else 'disabled'}",
                file=__import__("sys").stderr,
            )
        return self._reachable

    def _next_timestamp(self) -> int:
        with self._ts_lock:
            self._timestamp = max(self._timestamp + 1, int(time.time() * 1000))
            return self._timestamp

    def _put_robot(self, text: str, *, timestamp: int) -> bool:
        if self._fmt is None:
            return False
        if self._fmt == "wrapped":
            return self._client.put_tts_wrapped(
                text, timestamp=timestamp, interrupt=False
            )
        return self._client.put_tts_simple(text, timestamp=timestamp, interrupt=False)

    def speak(self, text: str, *, blocking: bool = False, attempt_id: str | None = None) -> None:
        if not text or not text.strip():
            return
        done = threading.Event() if blocking else None

        def stale() -> bool:
            if attempt_id is None:
                return False
            return attempt_id != self._current_attempt

        self._q.put(
            _SpeechJob(
                text=text.strip(),
                blocking=blocking,
                attempt_id=attempt_id,
                done=done,
                stale=stale if attempt_id is not None else None,
            )
        )
        if blocking and done is not None:
            deadline = time.monotonic() + TTS_IDLE_TIMEOUT_S + 2.0
            while time.monotonic() < deadline:
                if done.wait(timeout=0.2):
                    break
                if self._halt():
                    break
            else:
                _log.warning("robot TTS blocking wait timed out: %r", text)

    def _halt(self) -> bool:
        return self._stop.is_set() or (
            self._session_stop is not None and self._session_stop.is_set()
        )

    def shutdown(self, *, budget_s: float = ROBOT_STEP_BUDGET_S) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except Exception:  # noqa: BLE001
            pass
        self._thread.join(timeout=budget_s)
        if self._pending_ts is not None:
            self._client.delete_tts()

    def _run_one(self, job: _SpeechJob) -> None:
        if job.stale is not None and job.stale():
            return
        if job.attempt_id is not None and job.attempt_id != self._current_attempt:
            return

        ctx = (
            self._profiler_stage("robot_tts")
            if self._profiler_stage is not None
            else nullcontext()
        )
        with ctx:
            if not self._reachable or self._fmt is None:
                if self._allow_laptop_fallback:
                    self._laptop(job.text, job.blocking)
                elif job.done is not None:
                    job.done.set()
                return

            ts = self._next_timestamp()
            self._pending_ts = ts
            if not self._put_robot(job.text, timestamp=ts):
                _log.warning("robot TTS PUT failed for %r", job.text)
                if self._allow_laptop_fallback:
                    self._laptop(job.text, job.blocking)
                    if job.done is not None:
                        job.done.set()
                return

            ok, _ = wait_tts_idle(
                self._client,
                ts,
                timeout_s=TTS_IDLE_TIMEOUT_S,
                poll_s=TTS_POLL_INTERVAL_S,
                stop=self._session_stop,
            )
            self._pending_ts = None
            if not ok:
                _log.warning("robot TTS idle timeout for %r", job.text)
                if self._allow_laptop_fallback:
                    self._laptop(job.text, job.blocking)

        if job.done is not None:
            job.done.set()

    def _run(self) -> None:
        while not self._halt():
            try:
                job = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                break
            try:
                self._run_one(job)
            except Exception as exc:  # noqa: BLE001
                _log.warning("robot TTS worker error: %s", exc)
                if job.done is not None:
                    job.done.set()
            finally:
                self._q.task_done()

