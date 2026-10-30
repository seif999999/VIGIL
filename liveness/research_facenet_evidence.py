"""Research-only FaceNet evidence gate for local E2E auth.

Fail-closed rules (NOT production, NOT threshold changes):
  - Empty / tiny / blank SCRFD crops are unusable.
  - DeepFace opencv ``extract_faces(..., enforce_detection=False)`` must
    report confidence > 0 (rejects the known whole-crop fallback).
    That fallback MUST NOT contribute an identity MATCH distance.
  - After matching: a hit to a *low-norm enrolled vector* under MATCH_THRESHOLD
    is not usable identity evidence (dirty-gallery attractor / collapse basin).
    This is gallery-vector quality, not a query-norm ACCEPT/DENY threshold.
  - Embedding-norm floors alone are NOT used as the primary gate.

Invalid samples are omitted from the PAD-window distance list so median
aggregation cannot turn garbage into MATCH. If no valid samples remain,
identity is UNAVAILABLE -> DENY under existing routing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from facenet_identity import MATCH_THRESHOLD

EvidenceStatus = Literal[
    "valid",
    "invalid_crop",
    "invalid_deepface_extract",
    "invalid_scrfd_align",
    "embed_error",
    "rejected_near_zero_norm",
    "invalid_low_norm_gallery_hit",
]

# Enrolled vectors below this L2-norm are treated as unclean attractors for
# research matching (audit: gallery indices 8/10/11/22). Not a live query gate.
RESEARCH_GALLERY_VECTOR_NORM_MIN = 6.0


@dataclass(frozen=True)
class ResearchFaceNetEvidence:
    status: EvidenceStatus
    reason: str
    embedding: list[float] | None
    embed_norm: float | None
    opencv_confidence: float | None
    opencv_has_eyes: bool | None
    opencv_facial_area: dict[str, Any] | None
    crop_mean: float | None
    crop_std: float | None
    inference_ms: float

    @property
    def usable_for_match(self) -> bool:
        return self.status == "valid" and self.embedding is not None


def crop_is_usable(crop_bgr: np.ndarray | None) -> tuple[bool, str]:
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return False, "empty_crop"
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
        return False, "bad_crop_shape"
    h, w = int(crop_bgr.shape[0]), int(crop_bgr.shape[1])
    if h < 24 or w < 24:
        return False, f"crop_too_small:{w}x{h}"
    std = float(np.std(crop_bgr))
    # Blank / uniform crops (DeepFace fallback feedstock). Not an embedding-norm gate.
    if std < 1.0:
        return False, f"crop_near_uniform:std={std:.4f}"
    return True, "ok"


def deepface_extract_is_usable(extract: dict[str, Any]) -> tuple[bool, str]:
    """Reject the confirmed enforce_detection=False whole-image fallback.

    Primary signal (lab-confirmed): ``confidence <= 0`` with no real opencv
    face. Eye landmarks are logged but not required — many usable enrollment
    photos report confidence>0 without eye coords in DeepFace facial_area.
    """
    if not extract or extract.get("n", 0) <= 0:
        return False, "no_extract_faces"
    if extract.get("error"):
        return False, f"extract_error:{extract.get('error')}"
    conf = extract.get("confidence")
    if conf is None:
        return False, "missing_extract_confidence"
    if float(conf) <= 0.0:
        return False, "opencv_confidence_le_0_fallback"
    fa = extract.get("facial_area") or {}
    w, h = fa.get("w"), fa.get("h")
    if w is not None and h is not None:
        try:
            if int(w) < 16 or int(h) < 16:
                return False, f"facial_area_too_small:{w}x{h}"
        except (TypeError, ValueError):
            return False, "facial_area_unreadable"
    return True, "ok"


def evaluate_research_facenet_evidence(
    crop_bgr: np.ndarray | None,
    *,
    facenet: Any,
    opencv_extract_diag_fn: Any,
    min_query_embed_norm: float = 2.0,
) -> ResearchFaceNetEvidence:
    """Gate FaceNet evidence for research E2E matching (fail closed)."""
    ok_crop, crop_reason = crop_is_usable(crop_bgr)
    if not ok_crop or crop_bgr is None:
        return ResearchFaceNetEvidence(
            status="invalid_crop",
            reason=crop_reason,
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=None,
            crop_mean=None,
            crop_std=None,
            inference_ms=0.0,
        )

    crop_mean = float(np.mean(crop_bgr))
    crop_std = float(np.std(crop_bgr))

    try:
        extract = opencv_extract_diag_fn(crop_bgr)
    except Exception as exc:  # noqa: BLE001
        return ResearchFaceNetEvidence(
            status="invalid_deepface_extract",
            reason=f"extract_exception:{type(exc).__name__}:{exc}",
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=None,
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=0.0,
        )

    ok_ex, ex_reason = deepface_extract_is_usable(extract)
    conf = extract.get("confidence")
    has_eyes = extract.get("has_eyes")
    if not ok_ex:
        return ResearchFaceNetEvidence(
            status="invalid_deepface_extract",
            reason=ex_reason,
            embedding=None,
            embed_norm=None,
            opencv_confidence=float(conf) if conf is not None else None,
            opencv_has_eyes=bool(has_eyes) if has_eyes is not None else None,
            opencv_facial_area=extract.get("facial_area"),
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=0.0,
        )

    # Only embed after extract looks like a real face (avoids collapsed MATCH).
    emb, ms, err = facenet.embed_bgr(crop_bgr, enforce_detection=False)
    if emb is None or err:
        return ResearchFaceNetEvidence(
            status="embed_error",
            reason=f"embed_error:{err}",
            embedding=None,
            embed_norm=None,
            opencv_confidence=float(conf) if conf is not None else None,
            opencv_has_eyes=bool(has_eyes) if has_eyes is not None else None,
            opencv_facial_area=extract.get("facial_area"),
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=float(ms or 0.0),
        )

    emb_norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
    # Keep existing near-zero floor only (already present); not a collapse detector.
    if emb_norm < float(min_query_embed_norm):
        return ResearchFaceNetEvidence(
            status="rejected_near_zero_norm",
            reason=f"embed_norm<{min_query_embed_norm}",
            embedding=None,
            embed_norm=emb_norm,
            opencv_confidence=float(conf) if conf is not None else None,
            opencv_has_eyes=bool(has_eyes) if has_eyes is not None else None,
            opencv_facial_area=extract.get("facial_area"),
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=float(ms or 0.0),
        )

    return ResearchFaceNetEvidence(
        status="valid",
        reason="ok",
        embedding=list(emb),
        embed_norm=emb_norm,
        opencv_confidence=float(conf) if conf is not None else None,
        opencv_has_eyes=bool(has_eyes) if has_eyes is not None else None,
        opencv_facial_area=extract.get("facial_area"),
        crop_mean=crop_mean,
        crop_std=crop_std,
        inference_ms=float(ms or 0.0),
    )


def evaluate_research_facenet_evidence_scrfd(
    frame_bgr: np.ndarray | None,
    landmarks: Any,
    *,
    onnx_fwd: Any,
    min_query_embed_norm: float = 2.0,
    min_interocular_px: float | None = None,
    max_abs_yaw: float | None = None,
) -> ResearchFaceNetEvidence:
    """SCRFD 5-pt align → FaceNet ONNX (no DeepFace OpenCV redetect).

    Fail-closed on unusable landmarks, extreme yaw, blank warp, or embed errors.
    Does not bypass dirty-gallery hit checks (applied by the caller after match).
    """
    from research_facenet_scrfd_align import (
        DEFAULT_MAX_ABS_YAW_FOR_EMBED,
        DEFAULT_MIN_INTEROCULAR_PX,
        embed_with_scrfd_align,
    )

    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return ResearchFaceNetEvidence(
            status="invalid_crop",
            reason="empty_frame",
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=None,
            crop_mean=None,
            crop_std=None,
            inference_ms=0.0,
        )

    emb, aligned, fwd_ms, err = embed_with_scrfd_align(
        frame_bgr,
        landmarks,
        onnx_fwd=onnx_fwd,
        min_interocular_px=(
            DEFAULT_MIN_INTEROCULAR_PX
            if min_interocular_px is None
            else float(min_interocular_px)
        ),
        max_abs_yaw=(
            DEFAULT_MAX_ABS_YAW_FOR_EMBED
            if max_abs_yaw is None
            else float(max_abs_yaw)
        ),
    )
    crop_mean = (
        float(np.mean(aligned.aligned_bgr)) if aligned.aligned_bgr is not None else None
    )
    crop_std = (
        float(np.std(aligned.aligned_bgr)) if aligned.aligned_bgr is not None else None
    )
    facial_meta = {
        "preprocess": "scrfd_5pt_align",
        "yaw": aligned.yaw,
        "pitch": aligned.pitch,
        "interocular": aligned.interocular,
        "align_status": aligned.status,
    }
    if emb is None or err:
        return ResearchFaceNetEvidence(
            status="invalid_scrfd_align",
            reason=str(err or aligned.reason),
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=facial_meta,
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=float(fwd_ms or 0.0),
        )

    emb_norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
    if emb_norm < float(min_query_embed_norm):
        return ResearchFaceNetEvidence(
            status="rejected_near_zero_norm",
            reason=f"embed_norm<{min_query_embed_norm}",
            embedding=None,
            embed_norm=emb_norm,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=facial_meta,
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=float(fwd_ms or 0.0),
        )

    return ResearchFaceNetEvidence(
        status="valid",
        reason="ok_scrfd_5pt_align",
        embedding=list(emb),
        embed_norm=emb_norm,
        opencv_confidence=None,
        opencv_has_eyes=None,
        opencv_facial_area=facial_meta,
        crop_mean=crop_mean,
        crop_std=crop_std,
        inference_ms=float(fwd_ms or 0.0),
    )


def match_to_low_norm_gallery_is_invalid(
    *,
    gallery_norm: float | None,
    distance: float | None,
    threshold: float = MATCH_THRESHOLD,
    gallery_norm_min: float = RESEARCH_GALLERY_VECTOR_NORM_MIN,
) -> tuple[bool, str]:
    """True when nearest enrolled vector is an unclean low-norm attractor.

    Physical frames #5/#27 (2026-10-27): OpenCV conf>0 on real impostor crops,
    yet L2~1.9-3.1 to gallery[22] (norm~4.13). Conf>0 alone is insufficient.
    Rejecting *hits to low-norm gallery rows* is evidence-based gallery hygiene,
    not "deny because query norm is low."
    """
    if gallery_norm is None or distance is None:
        return False, "ok"
    if float(gallery_norm) < float(gallery_norm_min) and float(distance) < float(
        threshold
    ):
        return (
            True,
            f"nearest_gallery_norm={gallery_norm:.4f}<{gallery_norm_min} "
            f"with L2={distance:.4f}<{threshold}",
        )
    return False, "ok"
