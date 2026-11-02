"""Opt-in live FaceNet enrollment for the research E2E runner.

Captures SCRFD-align embeddings with per-frame frozen PAD REAL gating into a
separate JSON file (never the base --enrollment-db). Default runner behavior
is unchanged when flags are off.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from analyze_fasnet_temporal_aggregation import _decide_from_real_mass
from challenge1_pose import pose_from_landmarks
from facenet_identity import (
    NEAR_DUPLICATE_DISTANCE,
    empty_enrollment_db,
    ensure_identity_record,
    identity_embedding_count,
    is_near_duplicate,
    load_enrollments,
    save_enrollments,
)
from fasnet_liveness import FasNetClass, FasNetResult
from research_e2e_pad import (
    FROZEN_PAD_REAL_MIN,
    FROZEN_PAD_SPOOF_MIN,
    eval_from_observation,
)
from research_facenet_diag import crop_content_sha256_12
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
LIVE_ENROLL_TIMEOUT_S = 45.0
LIVE_ENROLL_MIN_EMBED_NORM = RESEARCH_GALLERY_VECTOR_NORM_MIN  # 6.0 — gallery quality floor


def live_gallery_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "live_enroll", False) or getattr(args, "live_gallery", False))


def add_live_enroll_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--live-enroll",
        action="store_true",
        help="Press E in the camera window to enroll a new identity (default: off)",
    )
    parser.add_argument(
        "--live-gallery",
        action="store_true",
        help="Merge data/identity_calibration/enrollments_live.json into the "
        "in-memory gallery at startup (no E key unless --live-enroll)",
    )
    parser.add_argument(
        "--enroll-name",
        default="",
        help="Identity name for live enroll (else console prompt on E)",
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


def resolve_enroll_name(
    enroll_name_arg: str | None,
    existing_names: set[str],
    *,
    prompt_fn: Callable[[str], str] = input,
) -> str | None:
    name = (enroll_name_arg or "").strip()
    if not name:
        try:
            name = prompt_fn("Live enroll — enter identity name: ").strip()
        except EOFError:
            name = ""
    if not name:
        print("[ABORT] Empty enrollment name.", file=sys.stderr)
        return None
    if name in existing_names:
        print(
            f"[ABORT] Name {name!r} already exists in the merged gallery.",
            file=sys.stderr,
        )
        return None
    return name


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


@dataclass
class LiveEnrollmentCapture:
    identity: str
    target_count: int = LIVE_ENROLL_TARGET_COUNT
    timeout_s: float = LIVE_ENROLL_TIMEOUT_S
    min_embed_norm: float = LIVE_ENROLL_MIN_EMBED_NORM
    embeddings: list[list[float]] = field(default_factory=list)
    yaws: list[float] = field(default_factory=list)
    frame_hashes: set[str] = field(default_factory=set)
    last_status: str = "hold still — collecting"
    last_reject: str = ""
    t0: float = field(default_factory=time.perf_counter)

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
    ) -> bool:
        """Return True if one embedding was accepted."""
        self.last_reject = ""
        face_decision = det.decision.value
        if det.face_count != 1 or face_decision != "FACE_OK":
            self.last_reject = (
                f"need 1 face (got {det.face_count}/{face_decision})"
            )
            return False
        pad_ok, pad_reason = frame_pad_state_real(face_decision=face_decision, fas=fas)
        if not pad_ok:
            self.last_reject = pad_reason
            return False
        f0 = det.faces[0]
        lm = getattr(f0, "landmarks", None)
        emb, aligned, _ms, err = embed_with_scrfd_align(
            frame_bgr, lm, onnx_fwd=onnx_fwd
        )
        if emb is None or err:
            self.last_reject = f"scrfd_align:{err or 'failed'}"
            return False
        if aligned.aligned_bgr is not None:
            fh = crop_content_sha256_12(aligned.aligned_bgr)
            if fh in self.frame_hashes:
                self.last_reject = "duplicate_frame"
                return False
            self.frame_hashes.add(fh)
        emb_norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
        if emb_norm < self.min_embed_norm:
            self.last_reject = f"low_norm:{emb_norm:.3f}<{self.min_embed_norm}"
            return False
        near, dist = is_near_duplicate(
            emb,
            self.embeddings,
            duplicate_distance=NEAR_DUPLICATE_DISTANCE,
        )
        if near:
            self.last_reject = f"near_dup:d={dist:.2f}"
            return False
        pose = pose_from_landmarks(lm) if lm is not None else None
        if pose is not None:
            self.yaws.append(float(pose.yaw))
        self.embeddings.append(list(emb))
        self.last_status = f"accepted {self.count}/{self.target_count}"
        return True

    def finish_ok(self) -> bool:
        return self.count >= self.target_count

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
) -> None:
    if len(embeddings) < LIVE_ENROLL_TARGET_COUNT:
        raise ValueError(
            f"Refusing partial save: {len(embeddings)} < {LIVE_ENROLL_TARGET_COUNT}"
        )
    db = load_live_enrollments(path)
    identities = db.setdefault("identities", {})
    if identity in identities:
        raise ValueError(f"Identity {identity!r} already in live file")
    identities[identity] = ensure_identity_record(
        {
            "display_name": identity,
            "embeddings": copy.deepcopy(embeddings),
            "source_images": [],
            "image_fingerprints": [],
        }
    )
    save_enrollments(db, path)


def append_enrollment_log(
    *,
    identity: str,
    n_embeddings: int,
    norm_summary: dict[str, float],
    yaw_spread: float | None,
    path: Path = DEFAULT_LIVE_ENROLL_LOG_PATH,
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
    }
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


def draw_live_enroll_overlay(frame: np.ndarray, cap: LiveEnrollmentCapture) -> None:
    lines = [
        f"LIVE ENROLL: {cap.identity}",
        cap.last_status,
        f"{cap.count}/{cap.target_count}  timeout={max(0, cap.timeout_s - (time.perf_counter() - cap.t0)):.0f}s",
    ]
    if cap.last_reject:
        lines.append(cap.last_reject)
    ys = cap.yaw_spread
    if ys is not None:
        lines.append(f"yaw_spread={ys:.3f} rad")
    y = 28
    for line in lines:
        cv2.putText(
            frame,
            line[:96],
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if cap.finish_ok() else (0, 220, 255),
            2,
        )
        y += 26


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
) -> tuple[bool, str]:
    """
    Blocking capture loop in the runner window. No auth decisions / Webots ACCEPT.
    Returns (success, message).
    """
    if on_hold_telemetry is not None:
        on_hold_telemetry()
    try:
        session = LiveEnrollmentCapture(identity=identity)
        last_eval = 0.0
        while not interrupt_check():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            display = frame.copy()
            now = time.perf_counter()
            if now - last_eval >= max(0.0, min_interval_s):
                last_eval = now
                det = detector.detect(frame)
                if det.face_count == 1 and det.decision.value == "FACE_OK":
                    f0 = det.faces[0]
                    fas = fasnet.analyze_full_frame(frame, f0.bbox)
                else:
                    fas = FasNetResult(
                        is_real=None,
                        antispoof_score=None,
                        predicted_class=FasNetClass.ERROR,
                        inference_ms=0.0,
                        facial_area_xywh=None,
                        error="no_face",
                    )
                session.try_add_frame(
                    frame,
                    det=det,
                    fas=fas,
                    onnx_fwd=facenet._onnx_fwd,
                )
            if session.finish_ok():
                break
            if session.timed_out:
                draw_live_enroll_overlay(display, session)
                cv2.imshow(window, display)
                poll_key(1)
                return (
                    False,
                    f"timeout: only {session.count}/{session.target_count} valid embeddings",
                )
            draw_live_enroll_overlay(display, session)
            cv2.imshow(window, display)
            key = poll_key(1) & 0xFF
            if key == 27:
                return False, "aborted (ESC)"
        if not session.finish_ok():
            return (
                False,
                f"incomplete: {session.count}/{session.target_count} embeddings",
            )
        save_live_identity_embeddings(
            identity, session.embeddings, path=live_path
        )
        ns = session.norm_summary()
        append_enrollment_log(
            identity=identity,
            n_embeddings=session.count,
            norm_summary=ns,
            yaw_spread=session.yaw_spread,
        )
        spread_s = (
            f"{session.yaw_spread:.3f} rad" if session.yaw_spread is not None else "n/a"
        )
        print(
            f"[OK] Live enroll {identity!r}: n={session.count} "
            f"norm_min={ns['min']:.3f} norm_mean={ns['mean']:.3f} "
            f"yaw_spread={spread_s} -> {live_path}"
        )
        return True, "saved"
    finally:
        if on_release_telemetry is not None:
            on_release_telemetry()
