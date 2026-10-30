"""Non-blocking single-client TCP server (no Webots imports; unit-testable).

Used for both the event port (5020) and the preview port (5021). ``poll()`` is
called once per simulation step and never blocks.
"""

from __future__ import annotations

import socket
import time
from typing import Callable

MAX_BYTES_PER_POLL = 256 * 1024


class NonBlockingServer:
    """Newest connection wins; reports bytes; survives disconnect/reconnect."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        name: str = "server",
        log: Callable[[str], None] = print,
        bind_retry_s: float = 2.0,
        on_connect: Callable[[], None] | None = None,
    ) -> None:
        self.host, self.port, self.name = host, int(port), name
        self._log = log
        self._bind_retry_s = float(bind_retry_s)
        self._on_connect = on_connect
        self._srv: socket.socket | None = None
        self._cli: socket.socket | None = None
        self._next_bind = 0.0
        self._bind_error_logged = False
        self.bind_error: str | None = None

    @property
    def listening(self) -> bool:
        return self._srv is not None

    @property
    def client_connected(self) -> bool:
        return self._cli is not None

    def _try_bind(self) -> None:
        now = time.monotonic()
        if now < self._next_bind:
            return
        self._next_bind = now + self._bind_retry_s
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((self.host, self.port))  # no SO_REUSEADDR: detect a busy port
            s.listen(1)
            s.setblocking(False)
        except OSError as exc:
            s.close()
            self.bind_error = str(exc)
            if not self._bind_error_logged:
                self._log(
                    f"{self.name}: cannot listen on {self.host}:{self.port}: {exc} (retrying)"
                )
                self._bind_error_logged = True
            return
        self._srv = s
        self.bind_error = None
        self._bind_error_logged = False
        self._log(f"{self.name}: listening on {self.host}:{self.port}")

    def _drop_client(self, why: str) -> None:
        if self._cli is not None:
            try:
                self._cli.close()
            except OSError:
                pass
            self._cli = None
            self._log(f"{self.name}: client disconnected ({why})")

    def poll(self) -> list[bytes]:
        """Accept/recv without blocking. Returns the byte chunks received."""
        if self._srv is None:
            self._try_bind()
            return []
        try:
            conn, addr = self._srv.accept()
            conn.setblocking(False)
            if self._cli is not None:
                self._drop_client("replaced by new connection")
            self._cli = conn
            if self._on_connect is not None:
                self._on_connect()
            self._log(f"{self.name}: client connected from {addr[0]}:{addr[1]}")
        except (BlockingIOError, InterruptedError):
            pass
        except OSError as exc:
            self._log(f"{self.name}: accept error: {exc}")
        chunks: list[bytes] = []
        if self._cli is None:
            return chunks
        total = 0
        while total < MAX_BYTES_PER_POLL:
            try:
                data = self._cli.recv(65536)
            except (BlockingIOError, InterruptedError):
                break
            except OSError as exc:  # reset / aborted
                self._drop_client(str(exc))
                break
            if not data:
                self._drop_client("closed by peer")
                break
            chunks.append(data)
            total += len(data)
        return chunks

    def close(self) -> None:
        self._drop_client("shutdown")
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None
