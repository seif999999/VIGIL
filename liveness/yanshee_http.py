"""Yanshee robot REST helpers (laptop-side only; no YanAPI import)."""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from typing import Any, Literal

import requests

_log = logging.getLogger(__name__)

HTTP_TIMEOUT_S = 3.0
ROBOT_HTTP_TIMEOUT_S = 3.0
REACHABILITY_TIMEOUT_S = 3.0
REACHABILITY_RETRIES = 2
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


def make_robot_session() -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.setdefault("User-Agent", "vigil-yanshee")
    return sess


_BATTERY_PERCENT_KEYS = ("percent", "level", "capacity", "value")
_VERSIONS_OPTIONAL_PROBE_DONE = False


def parse_battery_percent_json(data: Any) -> float | None:
    """Extract battery %% from Yanshee JSON (top-level or nested ``data``)."""
    if isinstance(data, (int, float)):
        return float(data)
    if not isinstance(data, dict):
        return None
    blocks: list[dict[str, Any]] = [data]
    inner = data.get("data")
    if isinstance(inner, dict):
        blocks.insert(0, inner)
    for block in blocks:
        for key in _BATTERY_PERCENT_KEYS:
            val = block.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    return None


def _safe_json_text(raw: bytes) -> Any:
    if not raw:
        return None
    text = raw.decode("utf-8", errors="replace").replace("\x00", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _body_snippet(content: bytes | None, *, limit: int = 200) -> str:
    if not content:
        return ""
    return content.decode("utf-8", errors="replace")[:limit]


def format_request_failure(
    url: str,
    *,
    exc: BaseException | None = None,
    resp: requests.Response | None = None,
) -> str:
    if exc is not None:
        return f"url={url} exception={type(exc).__name__}: {exc}"
    if resp is not None:
        return (
            f"url={url} status={resp.status_code} "
            f"body={_body_snippet(resp.content)!r}"
        )
    return f"url={url} failure=unknown"


class YansheeHttpClient:
    def __init__(self, robot_ip: str, *, session: requests.Session | None = None) -> None:
        self.robot_ip = robot_ip.strip()
        self.base = api_base(self.robot_ip)
        self._session = session or make_robot_session()
        self._session.trust_env = False

    def url_for(self, path: str) -> str:
        return f"{self.base}/{path.lstrip('/')}"

    def request(
        self,
        method: str,
        path: str,
        *,
        timeout: float = HTTP_TIMEOUT_S,
        **kwargs: Any,
    ) -> requests.Response | None:
        resp, _err = self.request_ex(method, path, timeout=timeout, **kwargs)
        return resp

    def request_ex(
        self,
        method: str,
        path: str,
        *,
        timeout: float | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> tuple[requests.Response | None, str | None]:
        if timeout is None:
            timeout = (ROBOT_HTTP_TIMEOUT_S, ROBOT_HTTP_TIMEOUT_S)
        elif isinstance(timeout, (int, float)):
            timeout = (float(timeout), float(timeout))
        url = self.url_for(path)
        try:
            resp = self._session.request(method, url, timeout=timeout, **kwargs)
            return resp, None
        except requests.RequestException as exc:
            return None, format_request_failure(url, exc=exc)

    def require_battery_reachable(self) -> dict[str, Any]:
        """API liveness: GET devices/battery, HTTP 200 and JSON ``code`` == 0."""
        url = self.url_for("devices/battery")
        last_err = f"url={url} failure=no attempts"
        attempts = 1 + REACHABILITY_RETRIES
        for _ in range(attempts):
            resp, err = self.request_ex(
                "GET",
                "devices/battery",
                timeout=REACHABILITY_TIMEOUT_S,
            )
            if err is not None:
                last_err = err
                continue
            assert resp is not None
            if resp.status_code != 200:
                last_err = format_request_failure(url, resp=resp)
                continue
            data = _safe_json_text(resp.content)
            if isinstance(data, dict) and data.get("code") == 0:
                return data
            last_err = (
                f"url={url} status=200 "
                f"body={_body_snippet(resp.content)!r} "
                "(expected JSON with code==0)"
            )
        raise RuntimeError(last_err)

    def verify_battery_reachable(self) -> tuple[bool, str]:
        try:
            self.require_battery_reachable()
            return True, ""
        except RuntimeError as exc:
            return False, str(exc)

    def log_optional_get(
        self,
        path: str,
        label: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Non-fatal probe (versions, volume, etc.)."""
        global _VERSIONS_OPTIONAL_PROBE_DONE
        if path.rstrip("/").endswith("devices/versions"):
            if _VERSIONS_OPTIONAL_PROBE_DONE:
                return
            _VERSIONS_OPTIONAL_PROBE_DONE = True
            if params is None:
                params = {"type": "soft"}
        resp, err = self.request_ex(
            "GET",
            path,
            timeout=REACHABILITY_TIMEOUT_S,
            params=params,
        )
        url = self.url_for(path)
        if err is not None:
            print(
                f"[DEBUG] Robot {label} optional GET: {err}",
                file=sys.stderr,
            )
            return
        assert resp is not None
        if not resp.ok:
            print(
                f"[DEBUG] Robot {label} optional GET: "
                f"{format_request_failure(url, resp=resp)}",
                file=sys.stderr,
            )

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
            except requests.RequestException as exc:
                _log.debug("mjpeg probe %s: %s", url, exc)
                continue
        return False, None

    def open_stream(
        self,
        resolution: str,
        *,
        timeout_s: float = ROBOT_HTTP_TIMEOUT_S,
    ) -> tuple[bool, str]:
        resp, err = self.request_ex(
            "POST",
            "visions/streams",
            json={"resolution": resolution},
            timeout=timeout_s,
        )
        url = self.url_for("visions/streams")
        if err is not None:
            return False, err
        assert resp is not None
        if resp.ok:
            return True, ""
        return False, format_request_failure(url, resp=resp)

    def close_stream(self, *, timeout_s: float = ROBOT_HTTP_TIMEOUT_S) -> bool:
        resp, _ = self.request_ex("DELETE", "visions/streams", timeout=timeout_s)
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
    ok, detail = client.verify_battery_reachable()
    if not ok:
        print(
            f"[WARN] Robot TTS startup skipped (API check failed): {detail}",
            file=sys.stderr,
        )
        return None
    client.log_optional_get("devices/versions", "versions", params={"type": "soft"})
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
    stop: Any | None = None,
) -> tuple[bool, float]:
    import threading

    t0 = time.perf_counter()
    deadline = time.time() + timeout_s
    stop_ev = stop if isinstance(stop, threading.Event) else None
    while time.time() < deadline:
        if stop_ev is not None and stop_ev.is_set():
            return False, time.perf_counter() - t0
        st = client.read_tts_status(timestamp)
        if st and str(st.get("status", "")).lower() == "idle":
            ts = st.get("timestamp")
            if ts is None or int(ts) == int(timestamp):
                return True, time.perf_counter() - t0
        if stop_ev is not None:
            if stop_ev.wait(timeout=min(poll_s, 0.2)):
                return False, time.perf_counter() - t0
        else:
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
