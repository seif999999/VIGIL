"""Opt-in live FaceNet enrollment for the research E2E runner.

Captures SCRFD-align embeddings with per-frame frozen PAD REAL gating into a
separate JSON file (never the base --enrollment-db). Default runner behavior
is unchanged when flags are off.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import queue
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np

from analyze_fasnet_temporal_aggregation import _decide_from_real_mass
from challenge1_pose import pose_from_landmarks
from challenge1_tts import purge_laptop_speech, speak_instruction
from facenet_identity import (
    empty_enrollment_db,
    ensure_identity_record,
    identity_embedding_count,
    load_enrollments,
    save_enrollments,
)
from research_e2e_perf import LatestFrameReader, read_fresh_frame, unpack_camera_read
from fasnet_liveness import FasNetClass, FasNetResult
from research_e2e_pad import (
    FROZEN_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    eval_from_observation,
    HypOCPadWindowBuffer,
    hypoc_real_min,
)
from research_e2e_decision import E2EPhase
from research_e2e_hud import build_simple_hud_model, draw_simple_hud_panel
from research_facenet_evidence import RESEARCH_GALLERY_VECTOR_NORM_MIN
from research_facenet_scrfd_align import embed_with_scrfd_align

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LIVE_ENROLLMENTS_PATH = (
    BASE_DIR / "data" / "identity_calibration" / "enrollments_live.json"
)
DEFAULT_LIVE_ENROLL_LOG_PATH = (
    BASE_DIR / "data" / "identity_calibration" / "live_enroll_log.jsonl"
)

# Enough samples for stable research windows (PAD min_valid=5, continuity min_valid=5)
# without a long capture session at ~2–5 Hz eval cadence.
LIVE_ENROLL_TARGET_COUNT = 15
LIVE_ENROLL_TIMEOUT_S = 25.0
LIVE_ENROLL_MIN_SAMPLE_SPACING_S = 0.150
LIVE_ENROLL_SAME_IMAGE_L2 = 0.30
LIVE_ENROLL_MIN_EMBED_NORM = RESEARCH_GALLERY_VECTOR_NORM_MIN  # 6.0 — gallery quality floor

# Voice-guided enrollment: face too small when SCRFD interocular distance (px) is below this.
LIVE_ENROLL_MIN_INTEROCULAR_PX = 40.0

_log = logging.getLogger(__name__)

ENROLL_PHRASE_START = "Look at the camera and hold still."
ENROLL_PHRASE_TURN_LEFT = "Slowly turn your head a little to the left."
ENROLL_PHRASE_TURN_RIGHT = "Now slowly turn a little to the right."
ENROLL_PHRASE_CENTER = "Now look straight at the camera."
ENROLL_PHRASE_SUCCESS = "You are registered. Welcome."
ENROLL_PHRASE_MOVE_CLOSER = "Please move closer."
ENROLL_PHRASE_ONE_PERSON = "Only one person, please."
ENROLL_PHRASE_FACE_CAMERA = "Please face the camera."
ENROLL_PHRASE_KEEP_IN_VIEW = "Please keep your face in view."
ENROLL_PHRASE_TRY_AGAIN = "Please try again."

# Max wait for first phrase playback before anchoring the enrollment clock.
ENROLL_ANCHOR_MAX_WAIT_S = 1.5

ENROLL_HINT_NONE = ""
ENROLL_HINT_MOVE_CLOSER = "move_closer"
ENROLL_HINT_MULTI_FACE = "multi_face"
ENROLL_HINT_FACE_CAMERA = "face_camera"
ENROLL_HINT_NO_FACE = "no_face"
ENROLL_HINT_DUPLICATE = "duplicate_frame"
ENROLL_HINT_TURN_BACK = "turn_back"
ENROLL_PHRASE_TURN_BACK = "Turn back a little."
ENROLL_HINT_PERSIST_S = 1.0
ENROLL_HINT_COOLDOWN_S = 3.0
# Frontal phase: one face visible but no new frame accepted for this long -> "move closer".
ENROLL_STALL_MOVE_CLOSER_S = 4.0
LIVE_ENROLL_MAX_ABS_YAW = 0.10
LIVE_ENROLL_TURN_COUNT_PER_SIDE = 5
LIVE_ENROLL_TURN_MIN_ABS_YAW = 0.15
LIVE_ENROLL_TURN_MAX_ABS_YAW = 0.90  # 11-11 live: natural turn 0.64-0.94
LIVE_ENROLL_TURN_SIDE_TIMEOUT_S = 12.0
GUI_PULSE_S = 0.02


def live_gallery_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "live_enroll", False) or getattr(args, "live_gallery", False))


def add_live_enroll_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--live-enroll",
        action="store_true",
        help="Deprecated in research E2E (E is always available); ignored there",
    )
    parser.add_argument(
        "--live-gallery",
        action="store_true",
        help="Deprecated: live enrollments file is always loaded at startup",
    )
    parser.add_argument(
        "--enroll-name",
        default="",
        help="Identity name for live enroll (else auto user_N)",
    )
    parser.add_argument(
        "--ignore-base-gallery",
        action="store_true",
        help="Deprecated: research E2E uses only the live enrollments JSON",
    )
    parser.add_argument(
        "--live-enrollments-path",
        type=Path,
        default=DEFAULT_LIVE_ENROLLMENTS_PATH,
        help="Separate live enrollment JSON (embeddings only)",
    )
    parser.add_argument(
        "--live-clear",
        metavar="NAME",
        default="",
        help="Remove one identity from the live enrollment file and exit",
    )
    parser.add_argument(
        "--live-clear-all",
        action="store_true",
        help="Clear the live enrollment file and exit",
    )
    parser.add_argument(
        "--enroll-debug",
        action="store_true",
        help="Per-frame enrollment diagnostics on stderr (phase=collect, rejects, yaw, PAD)",
    )


def load_live_enrollments(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_LIVE_ENROLLMENTS_PATH
    if not path.is_file():
        return empty_enrollment_db()
    return load_enrollments(path)


def merge_enrollment_galleries(
    base: dict[str, Any], live: dict[str, Any]
) -> dict[str, Any]:
    """Deep-merge live identities into a copy of base (in-memory only)."""
    merged = copy.deepcopy(base)
    identities = merged.setdefault("identities", {})
    for name, rec in (live.get("identities") or {}).items():
        live_rec = ensure_identity_record(copy.deepcopy(rec))
        if name in identities:
            dst = ensure_identity_record(identities[name])
            dst.setdefault("embeddings", []).extend(live_rec.get("embeddings") or [])
            if not dst.get("display_name"):
                dst["display_name"] = live_rec.get("display_name") or name
        else:
            identities[name] = live_rec
    return merged


def next_auto_enroll_name(existing_names: set[str]) -> str:
    """Next unused user_N across merged gallery names."""
    n = 1
    while True:
        candidate = f"user_{n}"
        if candidate not in existing_names:
            return candidate
        n += 1


def resolve_enroll_name(
    enroll_name_arg: str | None,
    existing_names: set[str],
    *,
    prompt_fn: Callable[[str], str] | None = None,
) -> str | None:
    """Resolve identity for live enroll. Never blocks on console input."""
    _ = prompt_fn  # legacy kwarg; console prompts removed
    name = (enroll_name_arg or "").strip()
    if not name:
        name = next_auto_enroll_name(existing_names)
    if name in existing_names:
        print(
            f"[ABORT] Name {name!r} already exists in the merged gallery.",
            file=sys.stderr,
        )
        return None
    return name


def frame_pad_turn_ok(*, face_decision: str, fas: FasNetResult) -> tuple[bool, str]:
    """Turned-face enrollment frames: reject only native SPOOF or SPOOF mass >= frozen SPOOF min.

    FasNet REAL mass drops on turned faces (robot 2026-11-24: 0.53-0.93); the strict
    REAL >= 0.95 gate stays on the frontal phase of the same enrollment session.
    """
    if face_decision != "FACE_OK":
        return False, f"face={face_decision}"
    if fas.error:
        return False, f"fasnet_error={fas.error}"
    native = fas.predicted_class.value if fas.predicted_class else None
    if native != FasNetClass.REAL.value:
        return False, f"pad_native={native}"
    spoof_c = fas.spoof_score_combined
    if spoof_c is not None and float(spoof_c) >= FROZEN_PAD_SPOOF_MIN:
        return False, "pad_state=SPOOF"
    return True, ""


def frame_pad_state_real(
    *,
    face_decision: str,
    fas: FasNetResult,
) -> tuple[bool, str]:
    """Per-frame frozen PAD REAL gate (same REAL/SPOOF mins as research E2E)."""
    if face_decision != "FACE_OK":
        return False, f"face={face_decision}"
    if fas.error:
        return False, f"fasnet_error={fas.error}"
    native = fas.predicted_class.value if fas.predicted_class else None
    if native != FasNetClass.REAL.value:
        return False, f"pad_native={native}"
    real_avg = fas.real_score_avg
    spoof_c = fas.spoof_score_combined
    if real_avg is None:
        return False, "pad_missing_real_mass"
    state = _decide_from_real_mass(
        float(real_avg),
        float(spoof_c) if spoof_c is not None else None,
        FROZEN_PAD_REAL_MIN,
        FROZEN_PAD_SPOOF_MIN,
    )
    if state != "REAL":
        return False, f"pad_state={state}"
    row = eval_from_observation(
        face_decision=face_decision,
        fasnet_native_class=native,
        fasnet_real_score_avg=real_avg,
        fasnet_spoof_score_combined=spoof_c,
        fasnet_error=fas.error,
    )
    if row.get("fasnet_error"):
        return False, "pad_eval_error"
    return True, "ok"


def enroll_pose_if_frontal(lm: Any) -> tuple[Any, bool]:
    """Return (pose or None, is_frontal) for enrollment landmarks."""
    if lm is None:
        return None, False
    try:
        pose = pose_from_landmarks(np.asarray(lm, dtype=np.float64))
    except Exception:  # noqa: BLE001
        return None, False
    if pose is None:
        return None, False
    return pose, abs(float(pose.yaw)) <= LIVE_ENROLL_MAX_ABS_YAW


@dataclass
class EnrollRejectStats:
    """Counts reject buckets for end-of-enrollment summary."""

    counts: Counter[str] = field(default_factory=Counter)

    def note(self, reason: str) -> None:
        key = (reason or "unknown").split(":")[0].strip() or "unknown"
        self.counts[key] += 1

    def dominant(self) -> str:
        if not self.counts:
            return "no_eval_rejects"
        return str(self.counts.most_common(1)[0][0])

    def summary(self) -> str:
        if not self.counts:
            return "none"
        parts = [f"{k}={v}" for k, v in sorted(self.counts.items())]
        return ", ".join(parts)


@dataclass
class LiveEnrollmentCapture:
    identity: str
    target_count: int = LIVE_ENROLL_TARGET_COUNT
    timeout_s: float = LIVE_ENROLL_TIMEOUT_S
    min_embed_norm: float = LIVE_ENROLL_MIN_EMBED_NORM
    embeddings: list[list[float]] = field(default_factory=list)
    arcface_embeddings: list[list[float]] = field(default_factory=list)
    yaws: list[float] = field(default_factory=list)
    last_accept_at: float = 0.0
    last_status: str = "hold still — collecting"
    last_reject: str = ""
    reject_stats: EnrollRejectStats = field(default_factory=EnrollRejectStats)
    t0: float = field(default_factory=time.perf_counter)
    phase: str = "frontal"  # "frontal" | "left" | "right"
    turned: dict[str, list[list[float]]] = field(
        default_factory=lambda: {"left": [], "right": []}
    )
    turned_arcface: dict[str, list[list[float]]] = field(
        default_factory=lambda: {"left": [], "right": []}
    )
    turned_yaws: dict[str, list[float]] = field(
        default_factory=lambda: {"left": [], "right": []}
    )
    phase_t0: float = 0.0
    pad_backend: str = "fasnet"

    @property
    def count(self) -> int:
        return len(self.embeddings)

    @property
    def timed_out(self) -> bool:
        return (time.perf_counter() - self.t0) >= self.timeout_s

    @property
    def yaw_spread(self) -> float | None:
        if len(self.yaws) < 2:
            return None
        return float(max(self.yaws) - min(self.yaws))

    def try_add_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        det: Any,
        fas: FasNetResult,
        onnx_fwd: Any,
        arcface: Any = None,
        now: float | None = None,
    ) -> bool:
        """Return True if one embedding was accepted."""
        self.last_reject = ""
        t_now = float(now if now is not None else time.perf_counter())
        if self.embeddings and (t_now - self.last_accept_at) < LIVE_ENROLL_MIN_SAMPLE_SPACING_S:
            return False
        face_decision = det.decision.value
        if det.face_count != 1 or face_decision != "FACE_OK":
            self.last_reject = (
                f"need 1 face (got {det.face_count}/{face_decision})"
            )
            self.reject_stats.note(self.last_reject)
            return False
        # Interocular px shrinks with head turn, so the size gate is frontal-only;
        # turned frames are still guarded by scrfd_align and low_norm below.
        if self.phase == "frontal" and face_too_small_for_enroll(det):
            self.last_reject = "face_too_small"
            self.reject_stats.note(self.last_reject)
            return False
        if self.pad_backend == "hypoc":
            pad_ok, pad_reason = True, ""
        elif self.phase == "frontal":
            pad_ok, pad_reason = frame_pad_state_real(face_decision=face_decision, fas=fas)
        else:
            pad_ok, pad_reason = frame_pad_turn_ok(face_decision=face_decision, fas=fas)
        if not pad_ok:
            self.last_reject = pad_reason
            self.reject_stats.note(pad_reason)
            return False
        f0 = det.faces[0]
        lm = getattr(f0, "landmarks", None)
        pose = enroll_pose_if_frontal(lm)[0]
        if self.phase == "frontal":
            if pose is None or abs(float(pose.yaw)) > LIVE_ENROLL_MAX_ABS_YAW:
                self.last_reject = "not_frontal"
                self.reject_stats.note(self.last_reject)
                return False
            embed_kwargs: dict[str, Any] = {}
        else:
            if pose is None:
                self.last_reject = "turn_too_small"
                self.reject_stats.note(self.last_reject)
                return False
            yaw = float(pose.yaw)
            sign_ok = yaw > 0 if self.phase == "left" else yaw < 0
            if abs(yaw) < LIVE_ENROLL_TURN_MIN_ABS_YAW:
                self.last_reject = "turn_too_small"
            elif not sign_ok:
                self.last_reject = "wrong_side"
            elif abs(yaw) > LIVE_ENROLL_TURN_MAX_ABS_YAW:
                self.last_reject = "turn_too_far"
            else:
                self.last_reject = ""
            if self.last_reject:
                self.reject_stats.note(self.last_reject)
                return False
            embed_kwargs = {"max_abs_yaw": LIVE_ENROLL_TURN_MAX_ABS_YAW + 0.05}
        emb, aligned, _ms, err = embed_with_scrfd_align(
            frame_bgr, lm, onnx_fwd=onnx_fwd, **embed_kwargs
        )
        if emb is None or err:
            self.last_reject = f"scrfd_align:{err or 'failed'}"
            self.reject_stats.note(self.last_reject)
            return False
        arc_list: list[float] | None = None
        if arcface is not None:
            arc_list, _ams, arc_err = arcface.embed(
                frame_bgr, lm, **embed_kwargs
            )
            if arc_list is None or arc_err:
                self.last_reject = f"arcface:{arc_err or 'failed'}"
                self.reject_stats.note(self.last_reject)
                return False
        emb_norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
        if emb_norm < self.min_embed_norm:
            self.last_reject = f"low_norm:{emb_norm:.3f}<{self.min_embed_norm}"
            self.reject_stats.note(self.last_reject)
            return False
        phase_list = (
            self.embeddings if self.phase == "frontal" else self.turned[self.phase]
        )
        if phase_list:
            prev = np.asarray(phase_list[-1], dtype=np.float64)
            cur = np.asarray(emb, dtype=np.float64)
            same_l2 = float(np.linalg.norm(cur - prev))
            if same_l2 < LIVE_ENROLL_SAME_IMAGE_L2:
                self.last_reject = f"same_image_l2:{same_l2:.3f}"
                self.reject_stats.note(self.last_reject)
                print(
                    f"[ENROLL] guard reject same_image L2={same_l2:.3f} "
                    f"< {LIVE_ENROLL_SAME_IMAGE_L2}",
                    file=sys.stderr,
                )
                return False
        if self.phase == "frontal":
            self.yaws.append(float(pose.yaw))
            self.embeddings.append(list(emb))
            if arc_list is not None:
                self.arcface_embeddings.append(list(arc_list))
            self.last_status = f"accepted {self.count}/{self.target_count}"
        else:
            self.turned_yaws[self.phase].append(float(pose.yaw))
            self.turned[self.phase].append(list(emb))
            if arc_list is not None:
                self.turned_arcface[self.phase].append(list(arc_list))
            self.last_status = (
                f"accepted {self.phase} {len(self.turned[self.phase])}/"
                f"{LIVE_ENROLL_TURN_COUNT_PER_SIDE}"
            )
        self.last_accept_at = t_now
        return True

    def phase_done(self) -> bool:
        if self.phase == "frontal":
            return self.count >= self.target_count
        return len(self.turned[self.phase]) >= LIVE_ENROLL_TURN_COUNT_PER_SIDE

    def finish_ok(self) -> bool:
        return self.count >= self.target_count

    def all_phases_done(self) -> bool:
        """True only when frontal AND both turned sides are complete."""
        return self.finish_ok() and all(
            len(self.turned[s]) >= LIVE_ENROLL_TURN_COUNT_PER_SIDE
            for s in ("left", "right")
        )

    def norm_summary(self) -> dict[str, float]:
        if not self.embeddings:
            return {"min": 0.0, "max": 0.0, "mean": 0.0}
        norms = [
            float(np.linalg.norm(np.asarray(e, dtype=np.float64)))
            for e in self.embeddings
        ]
        return {
            "min": float(min(norms)),
            "max": float(max(norms)),
            "mean": float(sum(norms) / len(norms)),
        }


def save_live_identity_embeddings(
    identity: str,
    embeddings: list[list[float]],
    *,
    path: Path,
    turned_embeddings: dict[str, list[list[float]]] | None = None,
    arcface_embeddings: list[list[float]] | None = None,
    turned_arcface_embeddings: dict[str, list[list[float]]] | None = None,
    voice_data: dict[str, Any] | None = None,
    pad_metadata: dict[str, Any] | None = None,
) -> None:
    if len(embeddings) < LIVE_ENROLL_TARGET_COUNT:
        raise ValueError(
            f"Refusing partial save: {len(embeddings)} < {LIVE_ENROLL_TARGET_COUNT}"
        )
    if turned_embeddings is not None:
        for side in ("left", "right"):
            n_side = len(turned_embeddings.get(side) or [])
            if n_side < LIVE_ENROLL_TURN_COUNT_PER_SIDE:
                raise ValueError(
                    f"Refusing partial save: turned {side} {n_side} < "
                    f"{LIVE_ENROLL_TURN_COUNT_PER_SIDE}"
                )
    db = load_live_enrollments(path)
    identities = db.setdefault("identities", {})
    if identity in identities:
        raise ValueError(f"Identity {identity!r} already in live file")
    rec: dict[str, Any] = {
        "display_name": identity,
        "embeddings": copy.deepcopy(embeddings),
        "source_images": [],
        "image_fingerprints": [],
    }
    if pad_metadata is not None:
        rec["enrollment_pad"] = copy.deepcopy(pad_metadata)
    if voice_data is not None:
        from c2_voice import voice_centroid
        if voice_centroid(voice_data) is None:
            raise ValueError("Refusing invalid voice enrollment")
        rec.update({key: copy.deepcopy(value) for key, value in voice_data.items() if key.startswith('voice_')})
    if turned_embeddings is not None:
        rec["turned_embeddings"] = {
            "left": copy.deepcopy(list(turned_embeddings["left"])),
            "right": copy.deepcopy(list(turned_embeddings["right"])),
        }
    if arcface_embeddings is not None:
        if len(arcface_embeddings) != len(embeddings):
            raise ValueError("arcface_embeddings count must match FaceNet embeddings")
        from arcface_identity import EMBEDDING_DIM as ARC_DIM, MODEL_NAME as ARC_MODEL

        for row in arcface_embeddings:
            if len(row) != ARC_DIM:
                raise ValueError(f"bad arcface dim {len(row)}")
        rec["arcface_embeddings"] = copy.deepcopy(list(arcface_embeddings))
        db["arcface_model"] = ARC_MODEL
    if turned_arcface_embeddings is not None:
        rec["turned_arcface_embeddings"] = {
            "left": copy.deepcopy(list(turned_arcface_embeddings["left"])),
            "right": copy.deepcopy(list(turned_arcface_embeddings["right"])),
        }
    identities[identity] = ensure_identity_record(rec)
    save_enrollments(db, path)


def append_enrollment_log(
    *,
    identity: str,
    n_embeddings: int,
    norm_summary: dict[str, float],
    yaw_spread: float | None,
    path: Path = DEFAULT_LIVE_ENROLL_LOG_PATH,
    n_left: int | None = None,
    n_right: int | None = None,
    yaw_left_min: float | None = None,
    yaw_left_max: float | None = None,
    yaw_right_min: float | None = None,
    yaw_right_max: float | None = None,
    pad_metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "identity": identity,
        "n_embeddings": n_embeddings,
        "embed_norm_min": norm_summary.get("min"),
        "embed_norm_max": norm_summary.get("max"),
        "embed_norm_mean": norm_summary.get("mean"),
        "yaw_spread_rad": yaw_spread,
        "n_left": n_left,
        "n_right": n_right,
        "yaw_left_min": yaw_left_min,
        "yaw_left_max": yaw_left_max,
        "yaw_right_min": yaw_right_min,
        "yaw_right_max": yaw_right_max,
    }
    if pad_metadata is not None:
        row.update(pad_metadata)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def clear_live_identity(name: str, *, path: Path) -> bool:
    db = load_live_enrollments(path)
    identities = db.get("identities") or {}
    if name not in identities:
        return False
    del identities[name]
    if not identities:
        if path.is_file():
            path.unlink()
        return True
    save_enrollments(db, path)
    return True


def clear_all_live(*, path: Path) -> None:
    if path.is_file():
        path.unlink()


def handle_live_clear_cli(args: argparse.Namespace) -> bool:
    """Run --live-clear / --live-clear-all. Returns True if CLI handled (caller should exit)."""
    path = Path(getattr(args, "live_enrollments_path", DEFAULT_LIVE_ENROLLMENTS_PATH))
    if getattr(args, "live_clear_all", False):
        clear_all_live(path=path)
        print(f"[OK] Cleared live enrollments at {path}")
        return True
    name = (getattr(args, "live_clear", "") or "").strip()
    if name:
        if clear_live_identity(name, path=path):
            print(f"[OK] Removed live identity {name!r} from {path}")
        else:
            print(f"[WARN] No live identity {name!r} in {path}", file=sys.stderr)
        return True
    return False


def face_interocular_px(det: Any) -> float | None:
    if getattr(det, "face_count", 0) != 1:
        return None
    faces = getattr(det, "faces", None) or []
    if not faces:
        return None
    lm = getattr(faces[0], "landmarks", None)
    if lm is None:
        return None
    pose = pose_from_landmarks(np.asarray(lm, dtype=np.float64))
    if pose is None:
        return None
    return float(pose.interocular)


def face_too_small_for_enroll(det: Any) -> bool:
    iod = face_interocular_px(det)
    if iod is None:
        bbox = getattr((det.faces or [None])[0], "bbox", None) if det.face_count == 1 else None
        if bbox and len(bbox) >= 4:
            w = abs(float(bbox[2]) - float(bbox[0]))
            h = abs(float(bbox[3]) - float(bbox[1]))
            return min(w, h) < LIVE_ENROLL_MIN_INTEROCULAR_PX * 2.0
        return False
    return iod < LIVE_ENROLL_MIN_INTEROCULAR_PX


class EnrollSpeechSequencer:
    """Sequential enrollment TTS: one phrase at a time, blocking until each finishes."""

    def __init__(
        self,
        *,
        speak_fn: Callable[..., None] = speak_instruction,
        on_playback_start: Callable[[str], None] | None = None,
        gui_pulse: Callable[[], None] | None = None,
    ) -> None:
        self._speak_fn = speak_fn
        self._on_playback_start = on_playback_start
        self._gui_pulse = gui_pulse
        self._q: queue.Queue[tuple[str, threading.Event | None]] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._worker, name="enroll-tts", daemon=True
        )
        self._thread.start()
        self.spoken: list[str] = []

    def _worker(self) -> None:
        while True:
            if self._stop.is_set() and self._q.empty():
                return
            try:
                phrase, done = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                if self._on_playback_start is not None:
                    self._on_playback_start(phrase)
                self._speak_fn(phrase, blocking=True)
            except Exception as exc:  # noqa: BLE001
                _log.warning("enrollment TTS failed (%s): %s", phrase, exc)
            self.spoken.append(phrase)
            if done is not None:
                done.set()
            self._q.task_done()

    def say(self, phrase: str) -> None:
        if not phrase:
            return
        self._q.put((phrase, None))

    def idle(self) -> bool:
        return self._q.unfinished_tasks == 0

    def _wait_with_pulse(self, predicate: Callable[[], bool], timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            if self._gui_pulse is not None:
                self._gui_pulse()
            else:
                time.sleep(GUI_PULSE_S)
        return predicate()

    def say_and_wait(self, phrase: str) -> None:
        if not phrase:
            return
        done = threading.Event()
        self._q.put((phrase, done))
        self._wait_with_pulse(done.is_set, 120.0)

    def flush(self, timeout_s: float = 60.0) -> None:
        if not self._wait_with_pulse(lambda: self._q.unfinished_tasks == 0, timeout_s):
            _log.warning("enrollment TTS flush timed out")

    def shutdown(self, *, flush_first: bool = True) -> None:
        if flush_first:
            self.flush()
        self._stop.set()
        self._thread.join(timeout=3.0)


def _enroll_debug_line(
    *,
    enabled: bool,
    elapsed: float,
    det: Any,
    fas: FasNetResult,
    session: LiveEnrollmentCapture,
    pad_ok: bool,
    accepted: bool,
) -> None:
    if not enabled:
        return
    iod = face_interocular_px(det)
    yaw = None
    if det.face_count == 1 and det.faces:
        lm = getattr(det.faces[0], "landmarks", None)
        if lm is not None:
            pose = pose_from_landmarks(np.asarray(lm, dtype=np.float64))
            if pose is not None:
                yaw = pose.yaw
    pad_native = fas.predicted_class.value if fas.predicted_class else None
    print(
        f"[ENROLL-DBG] t={elapsed:.2f}s phase=collect "
        f"faces={det.face_count}/{getattr(det.decision, 'value', det.decision)} "
        f"iod={iod if iod is not None else 'n/a'} yaw={yaw if yaw is not None else 'n/a'} "
        f"pad_ok={pad_ok} pad_native={pad_native} "
        f"real={fas.real_score_avg if fas.real_score_avg is None else round(float(fas.real_score_avg), 3)} "
        f"accepted={accepted} count={session.count}/{session.target_count} "
        f"reject={session.last_reject or '-'}",
        file=sys.stderr,
    )


def _spoken_failure_reason(
    session: LiveEnrollmentCapture,
    det: Any,
) -> str:
    if det.face_count > 1:
        return ENROLL_PHRASE_ONE_PERSON
    if det.face_count == 0 or getattr(det.decision, "value", "") in (
        "NO_FACE",
        "FACE_TOO_SMALL",
    ):
        return ENROLL_PHRASE_FACE_CAMERA
    dom = session.reject_stats.dominant()
    if dom in ("wrong_side", "turn_too_small", "turn_too_far"):
        return (
            ENROLL_PHRASE_TURN_LEFT
            if session.phase == "left"
            else ENROLL_PHRASE_TURN_RIGHT
        )
    if dom == "not_frontal":
        return ENROLL_PHRASE_FACE_CAMERA
    if dom == "face_too_small":
        return ENROLL_PHRASE_MOVE_CLOSER
    if dom.startswith("low_norm"):
        return ENROLL_PHRASE_FACE_CAMERA
    if dom.startswith("need 1 face"):
        return ENROLL_PHRASE_FACE_CAMERA
    if dom.startswith("pad") or "pad_" in dom:
        return ENROLL_PHRASE_FACE_CAMERA
    if dom == "no_eval_rejects":
        return ENROLL_PHRASE_FACE_CAMERA
    return dom.replace("_", " ").capitalize() + "."


def _print_enroll_reject_summary(session: LiveEnrollmentCapture) -> None:
    print(
        f"[ENROLL] reject_summary dominant={session.reject_stats.dominant()} "
        f"({session.reject_stats.summary()}) count={session.count}/"
        f"{session.target_count}",
        file=sys.stderr,
    )


def draw_live_enroll_overlay(
    frame: np.ndarray,
    cap: LiveEnrollmentCapture,
    *,
    elapsed_s: float,
    auth_mode: str = "challenge",
    hint_text: str = "",
) -> None:
    model = build_simple_hud_model(
        phase=E2EPhase.COLLECTING_PAD,
        last_reason="",
        auth_mode=auth_mode,
        pad_elapsed_s=0.0,
        pad_remain_s=0.0,
        live_fasnet_real=None,
        live_distance=None,
        live_recognized=None,
        identity_state=None,
        matched_name=None,
        live_matched_name=None,
        face_decision="FACE_OK",
        face_count=1,
        pad_state="—",
        enroll_count=cap.count,
        enroll_target=cap.target_count,
        enroll_elapsed_s=elapsed_s,
    )
    draw_simple_hud_panel(frame, replace(model, reason_line=hint_text) if hint_text else model)


def _enroll_failure_spoken_reason(session: LiveEnrollmentCapture, det: Any) -> str:
    return _spoken_failure_reason(session, det)


def enroll_success_line(identity: str) -> str:
    return ENROLL_PHRASE_SUCCESS.format(name=identity)


def enroll_hint_for_detection(det: Any, phase: str = "frontal") -> str:
    n = int(det.face_count)
    if n == 0:
        return ENROLL_HINT_NO_FACE
    if n > 1:
        return ENROLL_HINT_MULTI_FACE
    if phase == "frontal" and face_too_small_for_enroll(det):
        return ENROLL_HINT_MOVE_CLOSER
    if phase in ("left", "right") and getattr(det.decision, "value", det.decision) == "FACE_OK":
        lm = getattr(det.faces[0], "landmarks", None) if det.faces else None
        pose = enroll_pose_if_frontal(lm)[0]
        if pose is not None and abs(float(pose.yaw)) > LIVE_ENROLL_TURN_MAX_ABS_YAW:
            return ENROLL_HINT_TURN_BACK
    if phase == "frontal" and getattr(det.decision, "value", det.decision) == "FACE_OK":
        lm = getattr(det.faces[0], "landmarks", None) if det.faces else None
        if not enroll_pose_if_frontal(lm)[1]:
            return ENROLL_HINT_FACE_CAMERA
    return ENROLL_HINT_NONE


_ENROLL_HINT_PHRASES = {
    ENROLL_HINT_NO_FACE: ENROLL_PHRASE_KEEP_IN_VIEW,
    ENROLL_HINT_MULTI_FACE: ENROLL_PHRASE_ONE_PERSON,
    ENROLL_HINT_MOVE_CLOSER: ENROLL_PHRASE_MOVE_CLOSER,
    ENROLL_HINT_FACE_CAMERA: ENROLL_PHRASE_FACE_CAMERA,
    ENROLL_HINT_TURN_BACK: ENROLL_PHRASE_TURN_BACK,
}


@dataclass
class _EnrollHintState:
    hint: str = ENROLL_HINT_NONE
    since: float = 0.0
    last_spoken_at: float | None = None


def _maybe_speak_enroll_hint(
    state: _EnrollHintState,
    hint: str,
    now: float,
    speech: Any,
    *,
    started: bool,
) -> bool:
    """Speak a hint once it persisted, cooldown elapsed and speech is idle."""
    if hint != state.hint:
        state.hint = hint
        state.since = now
    if not started or hint == ENROLL_HINT_NONE:
        return False
    phrase = _ENROLL_HINT_PHRASES.get(hint)
    if phrase is None:
        return False
    if (now - state.since) < ENROLL_HINT_PERSIST_S:
        return False
    if (
        state.last_spoken_at is not None
        and (now - state.last_spoken_at) < ENROLL_HINT_COOLDOWN_S
    ):
        return False
    if not speech.idle():
        return False
    speech.say(phrase)
    state.last_spoken_at = now
    return True


@dataclass
class _EnrollWorkerPack:
    session: LiveEnrollmentCapture
    det: Any
    fas: FasNetResult
    pad_ok: bool
    hint: str
    accepted: bool
    now: float


def _session_worker_copy(session: LiveEnrollmentCapture) -> LiveEnrollmentCapture:
    return replace(
        session,
        embeddings=list(session.embeddings),
        yaws=list(session.yaws),
        turned={
            "left": list(session.turned["left"]),
            "right": list(session.turned["right"]),
        },
        turned_yaws={
            "left": list(session.turned_yaws["left"]),
            "right": list(session.turned_yaws["right"]),
        },
        arcface_embeddings=list(session.arcface_embeddings),
        turned_arcface={
            "left": list(session.turned_arcface["left"]),
            "right": list(session.turned_arcface["right"]),
        },
        reject_stats=EnrollRejectStats(counts=Counter(session.reject_stats.counts)),
    )


def _apply_session_from_worker(dst: LiveEnrollmentCapture, src: LiveEnrollmentCapture) -> None:
    dst.embeddings = src.embeddings
    dst.arcface_embeddings = src.arcface_embeddings
    dst.yaws = src.yaws
    dst.turned = src.turned
    dst.turned_arcface = src.turned_arcface
    dst.turned_yaws = src.turned_yaws
    dst.last_accept_at = src.last_accept_at
    dst.last_status = src.last_status
    dst.last_reject = src.last_reject
    dst.reject_stats = src.reject_stats


def _enroll_eval_on_worker(
    frame_bgr: np.ndarray,
    session: LiveEnrollmentCapture,
    *,
    detector: Any,
    fasnet: Any,
    onnx_fwd: Any,
    arcface: Any,
    profiler: Any | None,
    now: float,
    hypoc_worker: Any | None = None,
    hypoc_buffer: Any | None = None,
) -> _EnrollWorkerPack:
    if profiler is not None:
        with profiler.stage("enroll_detect"):
            det = detector.detect(frame_bgr)
    else:
        det = detector.detect(frame_bgr)
    if session.pad_backend == "hypoc":
        fas = FasNetResult(
            is_real=None, antispoof_score=None, predicted_class=None,
            inference_ms=0.0, facial_area_xywh=None,
        )
    elif det.face_count == 1 and det.decision.value == "FACE_OK":
        f0 = det.faces[0]
        if profiler is not None:
            with profiler.stage("enroll_pad"):
                fas = fasnet.analyze_full_frame(frame_bgr, f0.bbox)
        else:
            fas = fasnet.analyze_full_frame(frame_bgr, f0.bbox)
    else:
        fas = FasNetResult(
            is_real=None,
            antispoof_score=None,
            predicted_class=FasNetClass.ERROR,
            inference_ms=0.0,
            facial_area_xywh=None,
            error="no_face",
        )
    pad_ok = False
    if det.face_count == 1 and det.decision.value == "FACE_OK":
        if session.pad_backend == "hypoc":
            pad_ok = True
        else:
            pad_gate = frame_pad_state_real if session.phase == "frontal" else frame_pad_turn_ok
            pad_ok, _ = pad_gate(face_decision=det.decision.value, fas=fas)
    hint = enroll_hint_for_detection(det, session.phase)
    if profiler is not None:
        with profiler.stage("enroll_embed"):
            accepted = session.try_add_frame(
                frame_bgr,
                det=det,
                fas=fas,
                onnx_fwd=onnx_fwd,
                arcface=arcface,
                now=now,
            )
    else:
        accepted = session.try_add_frame(
            frame_bgr,
            det=det,
            fas=fas,
            onnx_fwd=onnx_fwd,
            arcface=arcface,
            now=now,
        )
    if (accepted and session.phase == "frontal" and session.pad_backend == "hypoc"
            and hypoc_worker is not None and hypoc_buffer is not None):
        face = det.faces[0]
        x1, y1, x2, y2 = face.bbox
        row = dict(face_decision="FACE_OK", pad_hypoc=None, perf_t=now)
        hypoc_buffer.frames.append(row)
        hypoc_worker.submit(frame_bgr, (x1, y1, x2 - x1, y2 - y1),
                            now, row, hypoc_buffer.scope, skip_if_busy=True)
    return _EnrollWorkerPack(
        session=session,
        det=det,
        fas=fas,
        pad_ok=pad_ok,
        hint=hint,
        accepted=accepted,
        now=now,
    )


def run_live_enroll_loop(
    *,
    cap: Any,
    window: str,
    detector: Any,
    fasnet: Any,
    facenet: Any,
    identity: str,
    live_path: Path,
    poll_key: Callable[[int], int],
    interrupt_check: Callable[[], bool],
    min_interval_s: float,
    on_hold_telemetry: Callable[[], None] | None = None,
    on_release_telemetry: Callable[[], None] | None = None,
    on_enroll_start: Callable[[], None] | None = None,
    on_enroll_progress: Callable[[int, int, str], None] | None = None,
    on_enroll_end: Callable[[bool, str], None] | None = None,
    speak_fn: Callable[..., None] = speak_instruction,
    clock: Callable[[], float] = time.perf_counter,
    enroll_debug: bool = False,
    profiler: Any | None = None,
    turn_phases: bool = True,
    auth_mode: str = "challenge",
    voice_enroll: Callable[[LiveEnrollmentCapture], tuple[dict[str, Any] | None, str]] | None = None,
    pad_backend: str = "fasnet",
    hypoc_worker: Any | None = None,
    arcface: Any | None = None,
) -> tuple[bool, str]:
    """
    Voice-guided blocking capture loop. Samples continuously until 15 valid
    embeddings or timeout. Does not use auth-loop FaceNet stages.

    ``turn_phases=False`` (passive mode): save right after the frontal phase;
    no left/right prompts, no CENTER phrase, no ``turned_embeddings`` key.
    """
    if arcface is None:
        from arcface_identity import ArcFaceIdentity

        arcface = ArcFaceIdentity()
        arcface.warm_up()
    if on_hold_telemetry is not None:
        on_hold_telemetry()
    first_phrase = ENROLL_PHRASE_START
    try:
        purge_laptop_speech()
    except Exception:  # noqa: BLE001
        pass
    anchor_at: list[float | None] = [None]
    anchor_event = threading.Event()

    def _on_playback_start(phrase: str) -> None:
        if phrase == first_phrase and not anchor_event.is_set():
            anchor_at[0] = clock()
            anchor_event.set()

    last_det: Any = SimpleNamespace(
        face_count=0, decision=SimpleNamespace(value="NO_FACE"), faces=[]
    )
    eval_last_cam_seq = 0
    last_eval_display_frame: np.ndarray | None = None
    hint_state = _EnrollHintState()
    base_cap = cap.unwrap() if hasattr(cap, "unwrap") else cap
    reader = base_cap if isinstance(base_cap, LatestFrameReader) else None
    preview_offer = getattr(cap, "offer", None) if base_cap is not cap else None
    eval_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enroll-eval")
    eval_future: Future[_EnrollWorkerPack] | None = None
    suppress_worker_results = False
    abort_latched = False
    worker_failed: str | None = None
    overlay_hint = ""
    hypoc_buffer = HypOCPadWindowBuffer(real_min=hypoc_real_min()) if pad_backend == "hypoc" else None
    pad_metadata = None
    try:
        if on_enroll_start is not None:
            on_enroll_start()
        session = LiveEnrollmentCapture(
            identity=identity, target_count=LIVE_ENROLL_TARGET_COUNT, pad_backend=pad_backend
        )

        def _read_display() -> tuple[bool, np.ndarray | None]:
            if reader is not None:
                ok, frame, _cam_seq, _is_new = read_fresh_frame(
                    reader,
                    eval_last_cam_seq,
                    interrupt_check=interrupt_check,
                    wait=False,
                )
                if ok and frame is not None and preview_offer is not None:
                    preview_offer(frame)
                return ok, frame
            if last_eval_display_frame is not None:
                return True, last_eval_display_frame
            return False, None

        def _read_eval_candidate() -> tuple[bool, np.ndarray | None, bool]:
            nonlocal eval_last_cam_seq, last_eval_display_frame
            if reader is not None:
                ok, frame, cam_seq, is_new = read_fresh_frame(
                    reader,
                    eval_last_cam_seq,
                    interrupt_check=interrupt_check,
                    wait=False,
                )
                if not ok or frame is None:
                    return False, None, False
                if is_new:
                    eval_last_cam_seq = cam_seq
                    if preview_offer is not None:
                        preview_offer(frame)
                return True, frame, is_new
            ok, frame, _seq = unpack_camera_read(cap.read())
            if not ok or frame is None:
                return False, None, False
            last_eval_display_frame = frame
            return True, frame, True

        def _draw_frame(hint_text: str = "") -> None:
            ok, frame = _read_display()
            if not ok or frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
            display = frame.copy()
            elapsed_s = clock() - session.t0
            draw_live_enroll_overlay(
                display,
                session,
                elapsed_s=elapsed_s,
                auth_mode=auth_mode,
                hint_text=hint_text,
            )
            cv2.imshow(window, display)

        def _latch_abort_key(key: int) -> None:
            nonlocal abort_latched
            if key in (27, ord("q"), ord("Q")):
                abort_latched = True

        def gui_pulse() -> None:
            text = overlay_hint
            if text == "" and now_hint_state_since(hint_state, clock()) >= ENROLL_HINT_PERSIST_S:
                text = (
                    "Adjust slightly, then hold still."
                    if hint_state.hint == ENROLL_HINT_DUPLICATE
                    else _ENROLL_HINT_PHRASES.get(hint_state.hint, "")
                )
            _draw_frame(text)
            _latch_abort_key(poll_key(1) & 0xFF)

        def now_hint_state_since(state: _EnrollHintState, now: float) -> float:
            return now - state.since

        speech = EnrollSpeechSequencer(
            speak_fn=speak_fn,
            on_playback_start=_on_playback_start,
            gui_pulse=gui_pulse,
        )
        speech.say(first_phrase)
        anchor_deadline = time.monotonic() + ENROLL_ANCHOR_MAX_WAIT_S
        while not anchor_event.is_set() and time.monotonic() < anchor_deadline:
            if interrupt_check():
                break
            gui_pulse()
            anchor_event.wait(timeout=0.05)
        session.t0 = float(anchor_at[0] if anchor_at[0] is not None else clock())
        last_eval = 0.0
        last_progress_emit: tuple[str, int] | None = None
        stall_count = session.count
        stall_since = session.t0

        def _apply_worker_pack(pack: _EnrollWorkerPack) -> None:
            nonlocal last_det, overlay_hint, last_progress_emit, stall_count, stall_since
            if interrupt_check():
                return
            _apply_session_from_worker(session, pack.session)
            det = pack.det
            fas = pack.fas
            now = pack.now
            accepted = pack.accepted
            last_det = det
            hint = pack.hint
            elapsed = now - session.t0
            if profiler is not None:
                profiler.note_enroll_eval(accepted=accepted)
            if hint == ENROLL_HINT_NONE and session.last_reject.startswith("same_image_l2:"):
                hint = ENROLL_HINT_DUPLICATE
            if session.count != stall_count:
                stall_count, stall_since = session.count, now
            elif (
                hint == ENROLL_HINT_NONE
                and session.phase == "frontal"
                and int(getattr(det, "face_count", 0)) == 1
                and now - stall_since >= ENROLL_STALL_MOVE_CLOSER_S
            ):
                hint = ENROLL_HINT_MOVE_CLOSER
            _maybe_speak_enroll_hint(
                hint_state, hint, now, speech,
                started=anchor_at[0] is not None,
            )
            _enroll_debug_line(
                enabled=enroll_debug,
                elapsed=elapsed,
                det=det,
                fas=fas,
                session=session,
                pad_ok=pack.pad_ok,
                accepted=accepted,
            )
            if session.phase == "frontal":
                prog_n, prog_target = session.count, session.target_count
            else:
                prog_n = len(session.turned[session.phase])
                prog_target = LIVE_ENROLL_TURN_COUNT_PER_SIDE
            prog_key = (session.phase, prog_n)
            if on_enroll_progress is not None and (
                prog_key != last_progress_emit or hint != ENROLL_HINT_NONE
            ):
                last_progress_emit = prog_key
                on_enroll_progress(prog_n, prog_target, hint)

        def _poll_eval_pending() -> None:
            nonlocal eval_future, suppress_worker_results, worker_failed
            if eval_future is None or not eval_future.done():
                return
            try:
                pack = eval_future.result()
            except Exception as exc:  # noqa: BLE001
                eval_future = None
                worker_failed = f"eval_worker:{type(exc).__name__}:{exc}"
                _log.warning("enrollment eval worker failed: %s", exc)
                return
            eval_future = None
            if pack is None or suppress_worker_results:
                return
            if interrupt_check() or abort_latched:
                return
            _apply_worker_pack(pack)

        def _advance_phase_if_done() -> bool:
            """Return True when all capture phases are finished."""
            nonlocal worker_failed, pad_metadata
            if not session.phase_done():
                return False
            if session.phase == "frontal":
                if hypoc_buffer is not None:
                    if hypoc_worker is not None:
                        hypoc_worker.finish(hypoc_buffer.scope, timeout=3.0)
                    decision = hypoc_buffer.decide_current()
                    pad_metadata = dict(
                        pad_backend="hypoc", pad_hypoc_median=decision.median_real,
                        pad_hypoc_n=decision.n_valid, pad_hypoc_threshold=hypoc_buffer.real_min,
                    )
                    print(f"[ENROLL] {pad_metadata}", file=sys.stderr)
                    if decision.state != "REAL":
                        worker_failed = ("pad_hypoc_insufficient" if decision.n_valid < 3
                                         else "pad_hypoc_spoof")
                        append_enrollment_log(
                            identity=identity, n_embeddings=session.count,
                            norm_summary=session.norm_summary(), yaw_spread=session.yaw_spread,
                            pad_metadata=dict(pad_metadata, reason=worker_failed),
                        )
                        return True
                _print_enroll_reject_summary(session)
                session.reject_stats = EnrollRejectStats()
                if not turn_phases:
                    return True
                speech.say_and_wait(ENROLL_PHRASE_TURN_LEFT)
                session.phase = "left"
                session.phase_t0 = clock()
            elif session.phase == "left":
                speech.say_and_wait(ENROLL_PHRASE_TURN_RIGHT)
                session.phase = "right"
                session.phase_t0 = clock()
                session.reject_stats = EnrollRejectStats()
            else:
                return True
            return False

        while not interrupt_check() and not abort_latched:
            now = clock()
            elapsed = now - session.t0
            overlay_hint = ""
            if now - hint_state.since >= ENROLL_HINT_PERSIST_S:
                overlay_hint = (
                    "Adjust slightly, then hold still."
                    if hint_state.hint == ENROLL_HINT_DUPLICATE
                    else _ENROLL_HINT_PHRASES.get(hint_state.hint, "")
                )

            if eval_future is not None and not eval_future.done():
                gui_pulse()
                if abort_latched or interrupt_check():
                    break
                time.sleep(GUI_PULSE_S)
                continue

            _poll_eval_pending()
            if worker_failed is not None:
                break
            if _advance_phase_if_done():
                break

            _draw_frame(overlay_hint)
            key = poll_key(1) & 0xFF
            _latch_abort_key(key)
            if abort_latched or key == 27:
                suppress_worker_results = True
                while eval_future is not None and not eval_future.done():
                    gui_pulse()
                    time.sleep(GUI_PULSE_S)
                _poll_eval_pending()
                eval_future = None
                speech.flush()
                _print_enroll_reject_summary(session)
                speech.shutdown(flush_first=False)
                if on_enroll_end is not None:
                    on_enroll_end(False, "aborted")
                return False, "aborted (ESC)"
            if session.phase != "frontal" and (
                clock() - session.phase_t0
            ) >= LIVE_ENROLL_TURN_SIDE_TIMEOUT_S:
                suppress_worker_results = True
                while eval_future is not None and not eval_future.done():
                    gui_pulse()
                    time.sleep(GUI_PULSE_S)
                _poll_eval_pending()
                eval_future = None
                speech.flush()
                _print_enroll_reject_summary(session)
                reason = _spoken_failure_reason(session, last_det)
                speech.say_and_wait(f"{reason} Please try again.")
                speech.shutdown(flush_first=False)
                if on_enroll_end is not None:
                    on_enroll_end(False, reason)
                return (
                    False,
                    f"timeout in {session.phase} phase: "
                    f"{len(session.turned[session.phase])}/"
                    f"{LIVE_ENROLL_TURN_COUNT_PER_SIDE}",
                )
            if session.phase == "frontal" and elapsed >= session.timeout_s:
                suppress_worker_results = True
                while eval_future is not None and not eval_future.done():
                    gui_pulse()
                    time.sleep(GUI_PULSE_S)
                _poll_eval_pending()
                eval_future = None
                speech.flush()
                _print_enroll_reject_summary(session)
                reason = _spoken_failure_reason(session, last_det)
                speech.say_and_wait(f"{reason} Please try again.")
                speech.shutdown(flush_first=False)
                if on_enroll_end is not None:
                    on_enroll_end(False, reason)
                return (
                    False,
                    f"timeout: only {session.count}/{session.target_count} valid embeddings",
                )
            if session.phase_done():
                if _advance_phase_if_done():
                    break
                continue
            if eval_future is None and not session.phase_done():
                ok, frame, is_new = _read_eval_candidate()
                if ok and frame is not None and is_new and now - last_eval >= max(0.0, min_interval_s):
                    last_eval = now
                    work_session = _session_worker_copy(session)
                    eval_now = now
                    eval_future = eval_executor.submit(
                        _enroll_eval_on_worker,
                        frame.copy(),
                        work_session,
                        detector=detector,
                        fasnet=fasnet,
                        onnx_fwd=facenet._onnx_fwd,
                        arcface=arcface,
                        profiler=profiler,
                        now=eval_now,
                        hypoc_worker=hypoc_worker,
                        hypoc_buffer=hypoc_buffer,
                    )
                elif not ok or frame is None:
                    time.sleep(GUI_PULSE_S)
        if worker_failed is not None:
            suppress_worker_results = True
            while eval_future is not None and not eval_future.done():
                gui_pulse()
                time.sleep(GUI_PULSE_S)
            eval_future = None
            speech.shutdown(flush_first=False)
            if on_enroll_end is not None:
                on_enroll_end(False, worker_failed)
            return False, worker_failed
        if interrupt_check() or abort_latched:
            suppress_worker_results = True
            while eval_future is not None and not eval_future.done():
                gui_pulse()
                time.sleep(GUI_PULSE_S)
            _poll_eval_pending()
            eval_future = None
            speech.shutdown(flush_first=False)
            if on_enroll_end is not None:
                on_enroll_end(False, "aborted")
            return False, "aborted"
        if not (session.all_phases_done() if turn_phases else session.finish_ok()):
            speech.flush()
            _print_enroll_reject_summary(session)
            reason = _spoken_failure_reason(session, last_det)
            speech.say_and_wait(f"{reason} Please try again.")
            speech.shutdown(flush_first=False)
            if on_enroll_end is not None:
                on_enroll_end(False, reason)
            return (
                False,
                f"incomplete: {session.count}/{session.target_count} embeddings "
                f"(phase={session.phase}, left={len(session.turned['left'])}, "
                f"right={len(session.turned['right'])})",
            )
        speech.flush()
        if turn_phases:
            speech.say_and_wait(ENROLL_PHRASE_CENTER)
        voice_data = None
        if voice_enroll is not None:
            voice_data, voice_reason = voice_enroll(session)
            if voice_data is None:
                speech.shutdown(flush_first=False)
                if on_enroll_end is not None:
                    on_enroll_end(False, voice_reason)
                return False, f"voice_enrollment_failed:{voice_reason}"
        save_live_identity_embeddings(
            identity,
            session.embeddings,
            path=live_path,
            turned_embeddings=session.turned if turn_phases else None,
            arcface_embeddings=list(session.arcface_embeddings),
            turned_arcface_embeddings=session.turned_arcface if turn_phases else None,
            voice_data=voice_data,
            **({"pad_metadata": pad_metadata} if pad_metadata is not None else {}),
        )
        ns = session.norm_summary()
        ly, ry = session.turned_yaws["left"], session.turned_yaws["right"]
        append_enrollment_log(
            identity=identity,
            n_embeddings=session.count,
            norm_summary=ns,
            yaw_spread=session.yaw_spread,
            n_left=len(session.turned["left"]) if turn_phases else None,
            n_right=len(session.turned["right"]) if turn_phases else None,
            yaw_left_min=min(ly) if ly else None,
            yaw_left_max=max(ly) if ly else None,
            yaw_right_min=min(ry) if ry else None,
            yaw_right_max=max(ry) if ry else None,
            **({"pad_metadata": pad_metadata} if pad_metadata is not None else {}),
        )
        _print_enroll_reject_summary(session)
        speech.say_and_wait(enroll_success_line(identity))
        speech.shutdown(flush_first=False)
        spread_s = (
            f"{session.yaw_spread:.3f} rad" if session.yaw_spread is not None else "n/a"
        )
        if turn_phases:
            print(
                f"[OK] Live enroll {identity!r}: n={session.count} "
                f"norm_min={ns['min']:.3f} norm_mean={ns['mean']:.3f} "
                f"yaw_spread={spread_s} n_left={len(session.turned['left'])} "
                f"n_right={len(session.turned['right'])} "
                f"yaw_left=[{min(ly):.3f},{max(ly):.3f}] "
                f"yaw_right=[{min(ry):.3f},{max(ry):.3f}] -> {live_path}"
            )
        else:
            print(
                f"[OK] Live enroll {identity!r} (frontal only): n={session.count} "
                f"norm_min={ns['min']:.3f} norm_mean={ns['mean']:.3f} "
                f"yaw_spread={spread_s} -> {live_path}"
            )
        if on_enroll_end is not None:
            on_enroll_end(True, "saved")
        return True, "saved"
    finally:
        eval_executor.shutdown(wait=True, cancel_futures=True)
        if on_release_telemetry is not None:
            on_release_telemetry()
