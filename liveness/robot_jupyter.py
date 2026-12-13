"""Minimal stdlib JupyterLab client: run one code cell on the Yanshee robot.

The robot serves UBTECH's JupyterLab on port 8888 without a password; code sent
here runs on the robot's Raspberry Pi. Stdlib only (no websocket package).
"""
from __future__ import annotations

import base64
import http.cookiejar
import re
import json
import os
import socket
import struct
import time
import urllib.request
import uuid

JUPYTER_PORT = 8888


class JupyterError(RuntimeError):
    pass


def _ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Client->server frames must be masked (RFC 6455)."""
    head = bytes([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack('>H', n)
    else:
        head += bytes([0x80 | 127]) + struct.pack('>Q', n)
    mask = os.urandom(4)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise JupyterError('websocket closed by robot')
        buf += chunk
    return buf


def _ws_recv(sock: socket.socket) -> tuple[int, bytes]:
    b0, b1 = _recv_exact(sock, 2)
    opcode, n = b0 & 0x0F, b1 & 0x7F
    if n == 126:
        n = struct.unpack('>H', _recv_exact(sock, 2))[0]
    elif n == 127:
        n = struct.unpack('>Q', _recv_exact(sock, 8))[0]
    mask = _recv_exact(sock, 4) if b1 & 0x80 else None
    data = _recv_exact(sock, n)
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return opcode, data


class RobotJupyter:
    def __init__(self, robot_ip: str, *, port: int = JUPYTER_PORT, timeout_s: float = 10.0):
        self.host, self.port, self.timeout_s = robot_ip.strip(), port, timeout_s
        self.base = f'http://{self.host}:{port}'
        self.cookies = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(self.cookies))
        # Robot clock can lag the laptop (seen 2026-12-13: robot 11 Nov), so the jar
        # drops _xsrf as already expired -> POST 403. Keep the raw value as fallback.
        self._xsrf_raw = ''

    def _xsrf(self) -> str:
        for c in self.cookies:
            if c.name == '_xsrf':
                return c.value
        return self._xsrf_raw

    def _cookie_header(self) -> str:
        parts = [f'{c.name}={c.value}' for c in self.cookies]
        if self._xsrf_raw and not any(c.name == '_xsrf' for c in self.cookies):
            parts.append(f'_xsrf={self._xsrf_raw}')
        return '; '.join(parts)

    def _http(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header('Content-Type', 'application/json')
        if self._xsrf():
            req.add_header('X-XSRFToken', self._xsrf())
            if not any(c.name == '_xsrf' for c in self.cookies):
                req.add_header('Cookie', self._cookie_header())
        try:
            with self.opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
        except Exception as exc:
            raise JupyterError(f'{method} {path} failed: {type(exc).__name__}: {exc}') from exc
        return json.loads(raw) if raw else {}

    def run(self, code: str, *, timeout_s: float = 20.0) -> str:
        """Execute ``code`` in a fresh kernel; return its stdout/stderr text."""
        try:  # sets the _xsrf cookie that some Jupyter versions require for POST
            with self.opener.open(self.base + '/lab', timeout=self.timeout_s) as resp:
                resp.read()
                for raw in resp.headers.get_all('Set-Cookie') or []:
                    m = re.match(r'\s*_xsrf=([^;]*)', raw)
                    if m:
                        self._xsrf_raw = m.group(1)
        except Exception:
            pass
        kernel = self._http('POST', '/api/kernels', {'name': 'python3'})
        kid = kernel.get('id')
        if not kid:
            raise JupyterError(f'no kernel id from robot: {kernel!r}')
        try:
            return self._execute(kid, code, timeout_s)
        finally:
            try:
                self._http('DELETE', f'/api/kernels/{kid}')
            except JupyterError:
                pass

    def _execute(self, kid: str, code: str, timeout_s: float) -> str:
        session = uuid.uuid4().hex
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            cookie = self._cookie_header()
            path = f'/api/kernels/{kid}/channels?session_id={session}'
            req = (f'GET {path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\n'
                   'Upgrade: websocket\r\nConnection: Upgrade\r\n'
                   f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n'
                   f'Origin: {self.base}\r\n' + (f'Cookie: {cookie}\r\n' if cookie else '') + '\r\n')
            sock.sendall(req.encode())
            head = b''
            while b'\r\n\r\n' not in head:
                head += _recv_exact(sock, 1)
            status_line = head.split(b'\r\n', 1)[0]
            if b' 101 ' not in status_line:
                raise JupyterError(f'websocket upgrade refused: {status_line!r}')
            msg_id = uuid.uuid4().hex
            msg = {
                'header': {'msg_id': msg_id, 'username': 'vigil', 'session': session,
                           'msg_type': 'execute_request', 'version': '5.3',
                           'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                'parent_header': {}, 'metadata': {}, 'channel': 'shell', 'buffers': [],
                'content': {'code': code, 'silent': False, 'store_history': False,
                            'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True},
            }
            sock.sendall(_ws_frame(json.dumps(msg).encode()))
            out, deadline = [], time.monotonic() + timeout_s
            sock.settimeout(max(1.0, timeout_s))
            while time.monotonic() < deadline:
                opcode, data = _ws_recv(sock)
                if opcode == 0x8:
                    raise JupyterError('robot kernel closed the websocket')
                if opcode != 0x1:
                    continue
                reply = json.loads(data)
                if (reply.get('parent_header') or {}).get('msg_id') != msg_id:
                    continue
                kind, content = reply.get('msg_type'), reply.get('content') or {}
                if kind == 'stream':
                    out.append(content.get('text', ''))
                elif kind == 'error':
                    raise JupyterError(f"robot code error: {content.get('ename')}: {content.get('evalue')}")
                elif kind == 'status' and content.get('execution_state') == 'idle':
                    return ''.join(out)
            raise JupyterError('robot code timed out')
        finally:
            try:
                sock.sendall(_ws_frame(b'', 0x8))
            except OSError:
                pass
            sock.close()
