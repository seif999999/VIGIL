"""Non-blocking decision sender: VIGIL research runner -> Webots robot.

The runner is the TCP *client*; the Webots controller listens (default port
5020) and only receives. One JSON object per line (UTF-8, ``\\n`` terminated).

Design rules (the auth runner must never be affected by the robot side):
  * default OFF: with no host configured every call is a no-op;
  * ``emit()`` never blocks and never raises - it only enqueues;
  * a background thread connects/reconnects and sends; on any failure the
    event is DROPPED (no unbounded buffering, no retry storm);
  * connection attempts are rate-limited (``reconnect_interval_s``).

Events: attempt_start, decision, challenge_prompt, challenge_result,
attempt_end. Carries no images, embeddings or credentials.
"""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

DEFAULT_PORT = 5020
PROTOCOL_VERSION = 1

EVENT_ATTEMPT_START = "attempt_start"
EVENT_DECISION = "decision"
EVENT_CHALLENGE_PROMPT = "challenge_prompt"
EVENT_CHALLENGE_RESULT = "challenge_result"
EVENT_ATTEMPT_END = "attempt_end"
EVENT_ENROLL_START = "enroll_start"
EVENT_ENROLL_PROGRESS = "enroll_progress"
EVENT_ENROLL_END = "enroll_end"
EVENTS: tuple[str, ...] = (
    EVENT_ATTEMPT_START,
    EVENT_DECISION,
    EVENT_CHALLENGE_PROMPT,
    EVENT_CHALLENGE_RESULT,
    EVENT_ATTEMPT_END,
    EVENT_ENROLL_START,
    EVENT_ENROLL_PROGRESS,
    EVENT_ENROLL_END,
)

SocketFactory = Callable[[str, int, float], Any]


def _default_socket_factory(host: str, port: int, timeout: float) -> socket.socket:
    return socket.create_connection((host, port), timeout=timeout)


def encode_event(seq: int, event: str, fields: dict[str, Any]) -> bytes:
    payload: dict[str, Any] = {
        "v": PROTOCOL_VERSION,
        "seq": seq,
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
    }
    payload.update(fields)
    return (json.dumps(payload, default=str, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


class WebotsDecisionSender:
    """Fire-and-forget JSON-lines sender. Safe to construct disabled."""

    def __init__(
        self,
        host: str | None = None,
        port: int = DEFAULT_PORT,
        *,
        connect_timeout_s: float = 0.25,
        send_timeout_s: float = 0.25,
        reconnect_interval_s: float = 2.0,
        queue_size: int = 64,
        socket_factory: SocketFactory = _default_socket_factory,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.host = host or None
        self.port = int(port)
        self.enabled = bool(self.host)
        self._connect_timeout_s = float(connect_timeout_s)
        self._send_timeout_s = float(send_timeout_s)
        self._reconnect_interval_s = float(reconnect_interval_s)
        self._factory = socket_factory
        self._clock = clock
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._sock: Any = None
        self._next_try = 0.0
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.sent = 0
        self.dropped = 0
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run, name="webots-decision-sender", daemon=True
            )
            self._thread.start()

    # -- public API ---------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._sock is not None

    def emit(self, event: str, **fields: Any) -> bool:
        """Enqueue an event. Returns False if disabled or dropped. Never raises."""
        if not self.enabled or self._stop.is_set():
            return False
        try:
            with self._seq_lock:
                self._seq += 1
                seq = self._seq
            data = encode_event(seq, event, fields)
            self._q.put_nowait(data)
            return True
        except Exception:  # noqa: BLE001 - queue.Full, bad field, anything
            self.dropped += 1
            return False

    def flush(self, timeout_s: float = 1.0) -> bool:
        """Wait until queued events were handled (sent or dropped)."""
        if not self.enabled:
            return True
        end = self._clock() + timeout_s
        while self._q.unfinished_tasks:
            if self._clock() >= end:
                return False
            time.sleep(0.005)
        return True

    def close(self, flush_timeout_s: float = 0.5) -> None:
        if self.enabled:
            self.flush(flush_timeout_s)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._close_sock()

    # -- worker -------------------------------------------------------------
    def _close_sock(self) -> None:
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def _ensure_connected(self) -> bool:
        if self._sock is not None:
            return True
        now = self._clock()
        if now < self._next_try:
            return False
        try:
            s = self._factory(self.host, self.port, self._connect_timeout_s)
            try:
                s.settimeout(self._send_timeout_s)
            except Exception:  # noqa: BLE001
                pass
            self._sock = s
            return True
        except Exception:  # noqa: BLE001
            self._next_try = now + self._reconnect_interval_s
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if self._ensure_connected():
                    try:
                        self._sock.sendall(data)
                        self.sent += 1
                    except Exception:  # noqa: BLE001
                        self.dropped += 1
                        self._close_sock()
                        self._next_try = self._clock() + self._reconnect_interval_s
                else:
                    self.dropped += 1
            finally:
                self._q.task_done()
