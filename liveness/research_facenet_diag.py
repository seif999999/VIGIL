"""Research-only FaceNet diagnostics for local E2E (not production).

Helps investigate collapsed / low-norm embeddings that falsely MATCH
low-norm gallery rows under MATCH_THRESHOLD=9.0 when DeepFace opencv
``extract_faces(..., enforce_detection=False)`` falls back to the whole
crop (confidence=0, no eyes).

Does not change thresholds, enrollment, FasNet, or production auth.
Never logs raw embedding vectors.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from facenet_identity import MATCH_THRESHOLD, MATCH_THRESHOLD_STATUS


@dataclass(frozen=True)
class NearestGalleryHit:
    identity_id: str | None
    gallery_index: int | None
    gallery_norm: float | None
    distance: float | None
    n_gallery: int


@dataclass(frozen=True)
class FaceNetEvalDiag:
    """Per-eval research diagnostics (no embeddings / no full images)."""

    frame_seq: int
    window_index: int
    face_count: int
    face_decision: str
    bbox_xyxy: tuple[int, int, int, int] | None
    yaw: float | None
    pitch: float | None
    interocular: float | None
    crop_w: int | None
    crop_h: int | None
    crop_mean: float | None
    crop_std: float | None
    crop_sha256_12: str | None
    embed_norm: float | None
    l2: float | None
    recognized: bool | None
    cand: str | None
    gallery_index: int | None
    gallery_norm: float | None
    opencv_extract_confidence: float | None
    opencv_has_eyes: bool | None
    opencv_facial_area: dict[str, Any] | None
    suspect_collapsed_embed: bool
    evidence_tag: str
    freshness: str


def crop_content_sha256_12(crop_bgr: np.ndarray) -> str:
    """Short content fingerprint for stale/dup detection (not biometric storage)."""
    arr = np.ascontiguousarray(crop_bgr)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:12]


def nearest_gallery_hit(
    embedding: list[float] | np.ndarray,
    enrollment_index: dict[str, Any],
    *,
    prefer_identity: str | None = None,
) -> NearestGalleryHit:
    """Return nearest enrolled vector index/norm for diagnostics."""
    query = np.asarray(embedding, dtype=np.float64).reshape(-1)
    matrices: dict[str, np.ndarray] = enrollment_index.get("matrices") or {}
    if not matrices:
        return NearestGalleryHit(None, None, None, None, 0)
    best_id: str | None = None
    best_idx: int | None = None
    best_dist = float("inf")
    best_gnorm: float | None = None
    n_total = 0
    _ = prefer_identity  # reserved for future identity-scoped diagnostics
    for ident_id, mat in matrices.items():
        n_total += int(mat.shape[0])
        dists = np.linalg.norm(mat - query, axis=1)
        i = int(dists.argmin())
        d = float(dists[i])
        if d < best_dist:
            best_dist = d
            best_id = ident_id
            best_idx = i
            best_gnorm = float(np.linalg.norm(mat[i]))
    return NearestGalleryHit(
        identity_id=best_id,
        gallery_index=best_idx,
        gallery_norm=best_gnorm,
        distance=None if best_idx is None else best_dist,
        n_gallery=n_total,
    )


def opencv_extract_diag(image_bgr: np.ndarray) -> dict[str, Any]:
    """DeepFace opencv extract_faces metadata (research; may be expensive)."""
    from deepface.modules import detection

    objs = detection.extract_faces(
        img_path=image_bgr,
        detector_backend="opencv",
        grayscale=False,
        enforce_detection=False,
        align=True,
        expand_percentage=0,
        anti_spoofing=False,
        max_faces=1,
    )
    if not objs:
        return {
            "confidence": None,
            "has_eyes": None,
            "facial_area": None,
            "face_mean": None,
            "face_std": None,
            "n": 0,
        }
    o0 = objs[0]
    fa = o0.get("facial_area") or {}
    face = o0.get("face")
    has_eyes = bool(fa.get("left_eye") is not None and fa.get("right_eye") is not None)
    return {
        "confidence": float(o0.get("confidence") or 0.0),
        "has_eyes": has_eyes,
        "facial_area": {
            "x": fa.get("x"),
            "y": fa.get("y"),
            "w": fa.get("w"),
            "h": fa.get("h"),
            "left_eye": fa.get("left_eye"),
            "right_eye": fa.get("right_eye"),
        },
        "face_mean": float(np.mean(face)) if face is not None else None,
        "face_std": float(np.std(face)) if face is not None else None,
        "n": len(objs),
    }


def suspect_collapsed_embed(
    *,
    embed_norm: float | None,
    l2: float | None,
    gallery_norm: float | None,
    opencv_confidence: float | None = None,
    opencv_has_eyes: bool | None = None,
) -> bool:
    """Heuristic flag for research logging — NOT a security decision gate.

    Window #4 pattern: query norm ~4.1–4.5, L2 ~1.6–3.4, matching gallery
    norms ~4.1. Blank DeepFace fallback: norm ~3.7, L2 ~1.96 to gallery[22].
    """
    if embed_norm is None:
        return False
    if opencv_confidence is not None and opencv_confidence <= 0.0:
        return True
    if opencv_has_eyes is False:
        return True
    if embed_norm < 6.0 and l2 is not None and l2 < 5.0:
        return True
    if (
        embed_norm < 6.0
        and gallery_norm is not None
        and gallery_norm < 6.0
        and l2 is not None
        and l2 < MATCH_THRESHOLD
    ):
        return True
    return False


def save_diag_capture(
    out_dir: Path,
    *,
    frame_bgr: np.ndarray,
    crop_bgr: np.ndarray | None,
    meta: dict[str, Any],
    stem: str,
) -> list[Path]:
    """Opt-in local dump of frame/crop + JSON sidecar (no upload)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    frame_path = out_dir / f"{stem}_frame.jpg"
    cv2.imwrite(str(frame_path), frame_bgr)
    written.append(frame_path)
    if crop_bgr is not None and crop_bgr.size:
        crop_path = out_dir / f"{stem}_crop.jpg"
        cv2.imwrite(str(crop_path), crop_bgr)
        written.append(crop_path)
    meta_path = out_dir / f"{stem}_meta.json"
    payload = {
        **meta,
        "match_threshold": MATCH_THRESHOLD,
        "match_threshold_status": MATCH_THRESHOLD_STATUS,
        "note": "Local research capture only; do not upload biometric media.",
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written.append(meta_path)
    return written


def diag_to_log_line(d: FaceNetEvalDiag) -> str:
    bbox = (
        f"{d.bbox_xyxy[0]},{d.bbox_xyxy[1]},{d.bbox_xyxy[2]},{d.bbox_xyxy[3]}"
        if d.bbox_xyxy
        else "—"
    )
    return (
        f"FACENET_DIAG frame=#{d.frame_seq} window=#{d.window_index} "
        f"faces={d.face_count}/{d.face_decision} bbox=[{bbox}] "
        f"yaw={d.yaw} pitch={d.pitch} iod={d.interocular} "
        f"crop={d.crop_w}x{d.crop_h} mean={d.crop_mean} std={d.crop_std} "
        f"hash={d.crop_sha256_12} emb_norm={d.embed_norm} L2={d.l2} "
        f"rec={d.recognized} cand={d.cand} "
        f"gal_idx={d.gallery_index} gal_norm={d.gallery_norm} "
        f"ocv_conf={d.opencv_extract_confidence} ocv_eyes={d.opencv_has_eyes} "
        f"suspect_collapsed={d.suspect_collapsed_embed} "
        f"tag={d.evidence_tag} fresh={d.freshness}"
    )


def gallery_low_norm_indices(
    enrollment_index: dict[str, Any],
    *,
    identity_id: str,
    norm_max: float = 6.0,
) -> list[tuple[int, float]]:
    mat = (enrollment_index.get("matrices") or {}).get(identity_id)
    if mat is None:
        return []
    norms = np.linalg.norm(mat, axis=1)
    return [(int(i), float(norms[i])) for i in range(len(norms)) if norms[i] < norm_max]
