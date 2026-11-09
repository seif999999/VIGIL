"""Yanshee robot REST helpers (laptop-side only; no YanAPI import)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

import requests

HTTP_TIMEOUT_S = 8.0
MJPEG_PROBE_TIMEOUT_S = 3.0
TTS_POLL_INTERVAL_S = 0.2
TTS_IDLE_TIMEOUT_S = 20.0
DEFAULT_ROBOT_RESOLUTION = "640x480"

MJPEG_PATH_CANDIDATES = (
    "stream.mjpg",
    "stream.mjpeg",
    "mjpeg",
    "video.mjpg",
)

TtsFormat = Literal["simple", "wrapped"]


def api_base(robot_ip: str) -> str:
    return f"http://{robot_ip.strip()}:9090/v1"


def _safe_json_text(raw: bytes) -> Any:
    if not raw:
        return None
    text = raw.decode("utf-8", errors="replace").replace("\x00", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


class YansheeHttpClient:
    def __init__(self, robot_ip: str, *, session: requests.Session | None = None) -> None:
        self.robot_ip = robot_ip.strip()
        self.base = api_base(self.robot_ip)
        self._session = session or requests.Session()
        self._session.headers.setdefault("User-Agent", "vigil-yanshee")

    def request(
        self,
        method: str,
        path: str,
        *,
        timeout: float = HTTP_TIMEOUT_S,
        **kwargs: Any,
    ) -> requests.Response | None:
        url = f"{self.base}/{path.lstrip('/')}"
        try:
            return self._session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException:
            return None

    def get_versions(self) -> bool:
        resp = self.request("GET", "devices/versions")
        return resp is not None and resp.ok

    def get_volume(self) -> int | None:
        resp = self.request("GET", "devices/volume")
        if resp is None or not resp.ok:
            return None
        data = _safe_json_text(resp.content)
        if isinstance(data, dict) and isinstance(data.get("volume"), (int, float)):
            return int(data["volume"])
        if isinstance(data, (int, float)):
            return int(data)
        return None

    def set_volume(self, level: int) -> bool:
        level = max(0, min(100, int(level)))
        resp = self.request("PUT", "devices/volume", json={"volume": level})
        return resp is not None and resp.ok

    def mjpeg_urls(self) -> list[str]:
        root = f"http://{self.robot_ip}:8000"
        return [f"{root}/{path}" for path in MJPEG_PATH_CANDIDATES]

    def probe_mjpeg_active(self) -> tuple[bool, str | None]:
        for url in self.mjpeg_urls():
            try:
                resp = self._session.get(
                    url,
                    stream=True,
                    timeout=MJPEG_PROBE_TIMEOUT_S,
                )
                if resp.status_code != 200:
                    resp.close()
                    continue
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "multipart" in ctype or "jpeg" in ctype or "mjpeg" in ctype:
                    chunk = next(resp.iter_content(chunk_size=4096), b"")
                    resp.close()
                    if chunk:
                        return True, url
                resp.close()
            except requests.RequestException:
                continue
        return False, None

    def open_stream(self, resolution: str) -> bool:
        resp = self.request(
            "POST",
            "visions/streams",
            json={"resolution": resolution},
        )
        return resp is not None and resp.ok

    def close_stream(self) -> bool:
        resp = self.request("DELETE", "visions/streams")
        return resp is not None and resp.ok

    def read_tts_status(self, timestamp: int) -> dict[str, Any] | None:
        resp = self.request(
            "GET",
            "voice/tts",
            params={"timestamp": int(timestamp)},
        )
        if resp is None or not resp.ok:
            return None
        data = _safe_json_text(resp.content)
        if not isinstance(data, dict):
            return None
        out: dict[str, Any] = {}
        for key in ("status", "state", "tts"):
            if key in data:
                out["status"] = str(data[key]).lower()
                break
        if "status" not in out and "status" in data:
            out["status"] = str(data["status"]).lower()
        if "timestamp" in data:
            try:
                out["timestamp"] = int(data["timestamp"])
            except (TypeError, ValueError):
                pass
        return out

    def put_tts_simple(
        self,
        text: str,
        *,
        timestamp: int,
        interrupt: bool = False,
    ) -> bool:
        resp = self.request(
            "PUT",
            "voice/tts",
            json={
                "tts": text,
                "interrupt": bool(interrupt),
                "timestamp": int(timestamp),
            },
        )
        return resp is not None and resp.ok

    def put_tts_wrapped(
        self,
        text: str,
        *,
        timestamp: int,
        interrupt: bool = False,
    ) -> bool:
        inner = json.dumps(
            {
                "text": text,
                "speed": 50,
                "volume": 50,
                "pitch": 50,
                "languageType": 1,
            },
            ensure_ascii=False,
        )
        resp = self.request(
            "PUT",
            "voice/tts",
            json={
                "tts": inner,
                "interrupt": bool(interrupt),
                "timestamp": int(timestamp),
            },
        )
        return resp is not None and resp.ok

    def delete_tts(self) -> bool:
        resp = self.request("DELETE", "voice/tts")
        return resp is not None and resp.ok


def detect_tts_format(client: YansheeHttpClient) -> TtsFormat | None:
    """Try simple then wrapped format with a short probe phrase."""
    if not client.get_versions():
        return None
    stamp = int(time.time() * 1000)
    for fmt, put_fn in (
        ("simple", client.put_tts_simple),
        ("wrapped", client.put_tts_wrapped),
    ):
        if not put_fn(" ", timestamp=stamp, interrupt=False):
            continue
        deadline = time.time() + TTS_IDLE_TIMEOUT_S
        while time.time() < deadline:
            st = client.read_tts_status(stamp)
            if st and st.get("status") == "idle":
                if st.get("timestamp", stamp) == stamp:
                    return fmt  # type: ignore[return-value]
                if st.get("timestamp") is None:
                    return fmt  # type: ignore[return-value]
            time.sleep(TTS_POLL_INTERVAL_S)
    return "simple"


def wait_tts_idle(
    client: YansheeHttpClient,
    timestamp: int,
    *,
    timeout_s: float = TTS_IDLE_TIMEOUT_S,
    poll_s: float = TTS_POLL_INTERVAL_S,
) -> tuple[bool, float]:
    t0 = time.perf_counter()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = client.read_tts_status(timestamp)
        if st and str(st.get("status", "")).lower() == "idle":
            ts = st.get("timestamp")
            if ts is None or int(ts) == int(timestamp):
                return True, time.perf_counter() - t0
        time.sleep(poll_s)
    return False, time.perf_counter() - t0


def speech_display_name(identity: str) -> str:
    ident = (identity or "").strip()
    m = re.match(r"user_(\d+)$", ident, re.IGNORECASE)
    if not m:
        return ident.replace("_", " ")
    n = int(m.group(1))
    words = (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    )
    if 0 <= n < len(words):
        return f"user {words[n]}"
    return f"user {n}"
