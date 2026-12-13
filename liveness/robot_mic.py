"""Use the Yanshee robot's own microphone for Challenge 2 (``--c2-mic robot``).

The robot API has no audio endpoint, so we run a tiny server on the robot via its
open JupyterLab (port 8888). It streams ``arecord`` 16 kHz mono PCM16 over TCP to
this laptop only. Robot-side server adapted from a classmate's working
``yanshee_mic_server.py`` (stdlib only, Python 3.5-compatible).

Timing: the robot has no shared clock with the laptop. Each 30 ms block is time-
stamped on the laptop as ``anchor + index * 30 ms``, where ``anchor`` is the
minimum of (arrival time - sample offset) over the last few seconds, i.e. the
least-delayed arrival. Remaining constant latency is small and inside the
lip-sync lag search (+/-300 ms). Lost samples are detected by a sample-count
check against arrival time and fail closed (``audio_clock_gap``).
"""
from __future__ import annotations

import collections
import socket
import threading
import time

import numpy as np

from c2_spike import BLOCK, RATE
from c2_voice import CONFIG, AudioRecorder
from robot_jupyter import RobotJupyter

ROBOT_MIC_PORT = 7071
ROBOT_MIC_DEVICE = 'default'
BLOCK_BYTES = BLOCK * 2
BLOCK_S = BLOCK / RATE
ANCHOR_WINDOW_BLOCKS = 200          # ~6 s of arrival history for the latency anchor
MAX_ARRIVAL_LAG_S = 1.5             # 12-09: 0.5 aborted live S3 on Wi-Fi jitter (524 ms); TCP keeps all bytes, stamps use the anchor timeline
OPEN_GUARD_S = 0.5                  # ignore audio right after open (robot speaker echo / clicks)
MIN_SPEECH_RUN_MS = 300             # shorter VAD bursts followed by silence are noise, not a reply

# Robot side (runs on the robot's Python 3.5: no f-strings, no annotations).
_SERVER = r'''
import socket, subprocess, sys, time
port, device, rate, ch, allowed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("0.0.0.0", port))
srv.listen(1)
srv.settimeout(30)
deadline = time.time() + 30
while True:
    try:
        conn, addr = srv.accept()
    except socket.timeout:
        sys.exit(0)
    if addr[0] == allowed:
        break
    conn.close()
    if time.time() > deadline:
        sys.exit(0)
srv.close()
err = open("/tmp/vigil_mic_arecord.txt", "wb")
p = subprocess.Popen(["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(rate), "-c", str(ch), "-t", "raw"],
                     stdout=subprocess.PIPE, stderr=err)
time.sleep(0.4)
if p.poll() is not None:
    err.close()
    msg = open("/tmp/vigil_mic_arecord.txt", "rb").read().decode("utf-8", "replace").replace("\n", " ")
    conn.sendall(("ERR " + msg + "\n").encode())
    conn.close()
    sys.exit(1)
conn.sendall(("OK %d %d\n" % (rate, ch)).encode())
try:
    while True:
        data = p.stdout.read(640 * ch)
        if not data:
            break
        conn.sendall(data)
except Exception:
    pass
finally:
    p.kill()
    conn.close()
'''

_LAUNCH = r'''
import subprocess, sys
subprocess.call(["pkill", "-f", "vigil_mic_server.py"])
f = open("/tmp/vigil_mic_server.py", "w")
f.write(%r)
f.close()
p = subprocess.Popen([sys.executable or "python3", "/tmp/vigil_mic_server.py", "%d", %r, "%d", "1", %r],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
print("STARTED %%d" %% p.pid)
'''


def laptop_ip_towards(robot_ip: str) -> str:
    """Local address the OS uses to reach the robot (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((robot_ip, ROBOT_MIC_PORT))
        return s.getsockname()[0]
    finally:
        s.close()


class RobotMicStream:
    """One TCP stream from the robot mic for the whole session; recorders tap it."""

    def __init__(self, robot_ip: str, *, port: int = ROBOT_MIC_PORT, device: str = ROBOT_MIC_DEVICE,
                 clock=time.perf_counter):
        self.robot_ip, self.port, self.device, self.clock = robot_ip.strip(), port, device, clock
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._listeners: list = []
        self._anchors: collections.deque = collections.deque(maxlen=ANCHOR_WINDOW_BLOCKS)
        self.blocks = 0
        self.error = ''

    def start(self, connect_timeout_s: float = 8.0) -> None:
        allowed = laptop_ip_towards(self.robot_ip)
        code = _LAUNCH % (_SERVER, self.port, self.device, RATE, allowed)
        out = RobotJupyter(self.robot_ip).run(code)
        if 'STARTED' not in out:
            raise RuntimeError(f'robot mic server did not start: {out.strip()!r}')
        deadline = time.monotonic() + connect_timeout_s
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection((self.robot_ip, self.port), timeout=3.0)
                break
            except OSError as exc:
                last_exc = exc
                time.sleep(0.3)
        else:
            raise RuntimeError(f'cannot connect to robot mic port {self.port}: {last_exc}')
        sock.settimeout(5.0)
        header = b''
        while not header.endswith(b'\n') and len(header) < 4096:
            chunk = sock.recv(1)
            if not chunk:
                break
            header += chunk
        line = header.decode('utf-8', 'replace').strip()
        if not line.startswith('OK'):
            sock.close()
            raise RuntimeError(f'robot mic refused: {line or "no header"}')
        parts = line.split()
        if len(parts) >= 3 and (int(parts[1]), int(parts[2])) != (RATE, 1):
            sock.close()
            raise RuntimeError(f'robot mic format {parts[1:]} != {RATE} Hz mono')
        sock.settimeout(1.0)
        self._sock = sock
        self._thread = threading.Thread(target=self._loop, name='robot-mic', daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        buf = b''
        while not self._stop.is_set():
            try:
                data = self._sock.recv(8192)
            except socket.timeout:
                self.error = 'robot mic stream stalled'
                continue
            except OSError as exc:
                self.error = f'robot mic stream error: {exc}'
                break
            if not data:
                self.error = 'robot mic stream closed'
                break
            arrival = self.clock()
            buf += data
            n = len(buf) // BLOCK_BYTES
            if not n:
                continue
            raw, buf = buf[:n * BLOCK_BYTES], buf[n * BLOCK_BYTES:]
            pcm = np.frombuffer(raw, dtype=np.int16)
            first = self.blocks
            self.blocks += n
            # The last complete block ended at most at `arrival`.
            self._anchors.append(arrival - self.blocks * BLOCK_S)
            anchor = min(self._anchors)
            lag = arrival - (anchor + self.blocks * BLOCK_S)
            with self._lock:
                listeners = list(self._listeners)
            for i in range(n):
                stamp = anchor + (first + i) * BLOCK_S
                block = pcm[i * BLOCK:(i + 1) * BLOCK]
                for cb in listeners:
                    cb(stamp, block, lag)

    def subscribe(self, cb) -> None:
        with self._lock:
            self._listeners.append(cb)

    def unsubscribe(self, cb) -> None:
        with self._lock:
            if cb in self._listeners:
                self._listeners.remove(cb)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class RobotMicRecorder(AudioRecorder):
    """AudioRecorder interface fed by RobotMicStream instead of a local sound card."""

    def __init__(self, *, stream: RobotMicStream, mic=None, config=CONFIG, clock=time.perf_counter):
        super().__init__(mic='robot', config=config, clock=clock)
        self._stream = stream
        self._t_open = None

    def _feed(self, stamp: float, data: np.ndarray, lag: float) -> None:
        try:
            # Skip the first OPEN_GUARD_S (robot speaker echo / clicks). No chunk yet means the
            # HUD keeps "Preparing microphone..." and shows "Speak now" only after the guard.
            if self.done.is_set() or stamp < self._t_open + OPEN_GUARD_S:
                return
            if lag > MAX_ARRIVAL_LAG_S:
                raise RuntimeError(f'audio_clock_gap: mic=robot arrival_lag={lag * 1000:.0f} ms')
            self.chunks.append((stamp, data.copy()))
            if self.vad.is_speech(data.tobytes(), RATE):
                if self.start_t is None:
                    self.start_t = stamp
                self.end_t = stamp + BLOCK_S
                self.speech_ms += 30
                self.silence_ms = 0
            elif self.start_t is not None:
                self.silence_ms += 30
            if self.start_t is not None and self.silence_ms >= self.config.end_silence_s * 1000:
                if self.speech_ms < MIN_SPEECH_RUN_MS:
                    # A click/echo, not the reply: keep listening for the real answer.
                    self.start_t = self.end_t = None
                    self.speech_ms = self.silence_ms = 0
                else:
                    self.ended_by_silence = True
                    self.done.set()
            elif len(self.chunks) * BLOCK_S >= self.config.max_record_s:
                self.done.set()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.done.set()

    def start(self):
        if not self._stream.alive:
            raise RuntimeError(f'robot mic not streaming: {self._stream.error or "not started"}')
        self._t_open = self.clock()
        self._stream.subscribe(self._feed)

    def stop(self):
        self._stream.unsubscribe(self._feed)


def robot_recorder_factory(stream: RobotMicStream):
    def factory(*, mic=None, config=CONFIG, clock=time.perf_counter):
        return RobotMicRecorder(stream=stream, mic=mic, config=config, clock=clock)
    return factory
