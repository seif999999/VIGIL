"""InsightFace buffalo_l ArcFace-512 identity (w600k_r50 ONNX, CPU).

SCRFD 5-point landmarks → similarity warp to the standard 112×112 ArcFace
template → ONNX → L2-normalised 512-d embedding. Gallery match by cosine
distance = 1 − cosine similarity.

Thresholds below were CALIBRATED 12-16 on robot data (dev 12-09, test 12-13/12-14).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from facenet_identity import (
    IdentityMatch,
    display_name_of,
)
from research_facenet_evidence import ResearchFaceNetEvidence
from research_facenet_scrfd_align import (
    DEFAULT_MAX_ABS_YAW_FOR_EMBED,
    DEFAULT_MIN_INTEROCULAR_PX,
    landmarks_array,
    scrfd_landmarks_usable,
)

MODEL_NAME = "w600k_r50"
EMBEDDING_DIM = 512
DEFAULT_ONNX_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "arcface_buffalo_l"
    / "w600k_r50.onnx"
)

# Single source for ArcFace identity thresholds. Calibrated 12-16 on genuine vs
# impostor distances only (cosine distance to the nearest gallery identity):
#   dev 12-09 Seif genuine per-attempt median n=57: p95 .151, max .349
#   test 12-13/14 Seif genuine n=109: max .226; impostors n=57 attempts: min .753,
#   worst single impostor frame .714; genuine challenge frames: max .480 (2 > .40).
THRESHOLD_STATUS = "CALIBRATED_20261216_ROBOT_DEV1209_TEST1213_1214"
ARC_MATCH_MAX = 0.40  # d < this → confident MATCH (FaceNet analogue 7.0)
ARC_UNKNOWN_MIN = 0.60  # d >= this → UNKNOWN (FaceNet analogue 9.0)
ARC_SAME_FACE_MAX = 0.50  # per-frame same-face rule during C1/C2
ARC_MATCH_THRESHOLD = ARC_UNKNOWN_MIN

# InsightFace 5-point template at 112×112 (L-eye, R-eye, nose, L-mouth, R-mouth).
_ARC_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
ARCFACE_INPUT_HW = (112, 112)


def cosine_distance(a: Any, b: Any) -> float:
    """Cosine distance for L2-normalised vectors (0 = identical)."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape:
        raise ValueError(f"shape mismatch {va.shape} vs {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    va = va / na
    vb = vb / nb
    return float(1.0 - np.dot(va, vb))


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v
    return v / n


def align_bgr_arcface_5pt(
    image_bgr: np.ndarray,
    landmarks: Any,
    *,
    min_interocular_px: float = DEFAULT_MIN_INTEROCULAR_PX,
    max_abs_yaw: float = DEFAULT_MAX_ABS_YAW_FOR_EMBED,
) -> tuple[np.ndarray | None, str, float | None, float | None, float | None]:
    """Warp to 112×112 BGR uint8; returns (aligned, reason, yaw, pitch, iod)."""
    ok, reason, yaw, pitch, iod = scrfd_landmarks_usable(
        landmarks,
        min_interocular_px=min_interocular_px,
        max_abs_yaw=max_abs_yaw,
    )
    if not ok:
        return None, reason, yaw, pitch, iod
    arr = landmarks_array(landmarks)
    assert arr is not None
    src = arr.astype(np.float32)
    dst = _ARC_112.astype(np.float32)
    m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if m is None:
        return None, "estimateAffinePartial2D_failed", yaw, pitch, iod
    h, w = ARCFACE_INPUT_HW
    aligned = cv2.warpAffine(
        image_bgr,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if float(np.std(aligned)) < 1.0:
        return None, f"aligned_near_uniform:std={float(np.std(aligned)):.4f}", yaw, pitch, iod
    return aligned, "ok", yaw, pitch, iod


def aligned_bgr_to_nchw_blob(aligned_bgr: np.ndarray) -> np.ndarray:
    """InsightFace recognition blob: NCHW float32."""
    return cv2.dnn.blobFromImage(
        aligned_bgr,
        1.0 / 127.5,
        ARCFACE_INPUT_HW,
        (127.5, 127.5, 127.5),
        swapRB=True,
    )


class ArcFaceIdentity:
    """Lazy ONNXRuntime session; batch-friendly single-face embed."""

    def __init__(self, *, model_path: Path | None = None) -> None:
        self._model_path = model_path or DEFAULT_ONNX_PATH
        self._session: Any = None
        self._input_name: str | None = None
        self._warmed = False
        self._init_ms: float | None = None

    @property
    def init_ms(self) -> float | None:
        return self._init_ms

    def warm_up(self) -> None:
        if self._warmed:
            return
        t0 = time.perf_counter()
        import onnxruntime as ort

        if not self._model_path.is_file():
            raise FileNotFoundError(f"ArcFace ONNX missing: {self._model_path}")
        self._session = ort.InferenceSession(
            str(self._model_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})
        self._init_ms = (time.perf_counter() - t0) * 1000.0
        self._warmed = True

    def forward_batch(self, blobs: np.ndarray) -> tuple[np.ndarray, float]:
        """blobs: (N,3,112,112) → unit-normalised (N,512)."""
        self.warm_up()
        assert self._session is not None and self._input_name is not None
        t0 = time.perf_counter()
        out = self._session.run(None, {self._input_name: blobs})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        out = np.asarray(out, dtype=np.float64)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        out = out / norms
        return out, ms

    def embed(
        self,
        frame_bgr: np.ndarray,
        landmarks5: Any,
        *,
        min_interocular_px: float = DEFAULT_MIN_INTEROCULAR_PX,
        max_abs_yaw: float = DEFAULT_MAX_ABS_YAW_FOR_EMBED,
    ) -> tuple[list[float] | None, float, str | None]:
        """One face → normalised 512-d list or error."""
        aligned, reason, _y, _p, _i = align_bgr_arcface_5pt(
            frame_bgr,
            landmarks5,
            min_interocular_px=min_interocular_px,
            max_abs_yaw=max_abs_yaw,
        )
        if aligned is None:
            return None, 0.0, reason
        blob = aligned_bgr_to_nchw_blob(aligned)
        vecs, ms = self.forward_batch(blob)
        emb = l2_normalize(vecs[0])
        return list(emb.astype(np.float64)), ms, None

    def embed_bgr_aligned(self, aligned_bgr: np.ndarray) -> tuple[list[float] | None, float, str | None]:
        """Embed a pre-aligned 112×112 BGR crop."""
        if aligned_bgr is None or aligned_bgr.size == 0:
            return None, 0.0, "empty_aligned"
        blob = aligned_bgr_to_nchw_blob(aligned_bgr)
        vecs, ms = self.forward_batch(blob)
        return list(l2_normalize(vecs[0]).astype(np.float64)), ms, None


def build_arcface_enrollment_index(enrollments: dict[str, Any]) -> dict[str, Any]:
    identities = enrollments.get("identities", {}) or {}
    matrices: dict[str, np.ndarray] = {}
    display_names: dict[str, str] = {}
    for ident_id, rec in identities.items():
        embeds = rec.get("arcface_embeddings") or []
        if not embeds:
            continue
        mat = np.asarray(embeds, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != EMBEDDING_DIM:
            continue
        rows = np.stack([l2_normalize(mat[i]) for i in range(mat.shape[0])])
        matrices[ident_id] = rows
        display_names[ident_id] = display_name_of(rec, ident_id)
    return {"matrices": matrices, "display_names": display_names, "metric": "cosine"}


def match_arcface_identity(
    embedding: list[float],
    enrollments: dict[str, Any],
    *,
    threshold: float = ARC_MATCH_THRESHOLD,
    enrollment_index: dict[str, Any] | None = None,
) -> IdentityMatch:
    best_id: str | None = None
    best_dist = float("inf")
    all_distances: dict[str, float] = {}
    identities = enrollments.get("identities", {})
    query = l2_normalize(np.asarray(embedding, dtype=np.float64))

    index = enrollment_index or build_arcface_enrollment_index(enrollments)
    matrices: dict[str, np.ndarray] = index.get("matrices") or {}
    display_names: dict[str, str] = index.get("display_names") or {}

    for ident_id, mat in matrices.items():
        # mat rows are unit vectors; cosine distance = 1 - dot
        sims = mat @ query
        d = float(1.0 - np.max(sims))
        all_distances[ident_id] = d
        if d < best_dist:
            best_dist = d
            best_id = ident_id

    if not matrices:
        for ident_id, rec in identities.items():
            embeds = rec.get("arcface_embeddings") or []
            if not embeds:
                continue
            dists = [cosine_distance(embedding, e) for e in embeds]
            d = float(min(dists))
            all_distances[ident_id] = d
            if d < best_dist:
                best_dist = d
                best_id = ident_id

    recognized = best_id is not None and best_dist < threshold
    disp = None
    disp_cand = None
    if best_id is not None:
        disp_cand = display_names.get(best_id) or display_name_of(
            identities.get(best_id) or {}, best_id
        )
        if recognized:
            disp = disp_cand
    return IdentityMatch(
        recognized=bool(recognized),
        identity=best_id if recognized else None,
        best_identity_candidate=best_id,
        best_distance=None if best_id is None else float(best_dist),
        distances=all_distances,
        threshold=threshold,
        threshold_status=THRESHOLD_STATUS,
        embedding_dim=len(embedding),
        inference_ms=0.0,
        error=None,
        display_name=disp,
        display_name_candidate=disp_cand,
    )


def evaluate_research_arcface_evidence_scrfd(
    frame_bgr: np.ndarray | None,
    landmarks: Any,
    *,
    arcface: ArcFaceIdentity,
    min_interocular_px: float | None = None,
    max_abs_yaw: float | None = None,
) -> ResearchFaceNetEvidence:
    """SCRFD 5-pt align → ArcFace ONNX (research E2E evidence object)."""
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
    aligned, reason, yaw, pitch, iod = align_bgr_arcface_5pt(
        frame_bgr,
        landmarks,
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
    crop_mean = float(np.mean(aligned)) if aligned is not None else None
    crop_std = float(np.std(aligned)) if aligned is not None else None
    facial_meta = {
        "preprocess": "scrfd_5pt_align_arcface",
        "yaw": yaw,
        "pitch": pitch,
        "interocular": iod,
    }
    if aligned is None:
        return ResearchFaceNetEvidence(
            status="invalid_scrfd_align",
            reason=str(reason),
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=facial_meta,
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=0.0,
        )
    emb, ms, err = arcface.embed_bgr_aligned(aligned)
    if emb is None or err:
        return ResearchFaceNetEvidence(
            status="embed_error",
            reason=str(err or "embed_failed"),
            embedding=None,
            embed_norm=None,
            opencv_confidence=None,
            opencv_has_eyes=None,
            opencv_facial_area=facial_meta,
            crop_mean=crop_mean,
            crop_std=crop_std,
            inference_ms=float(ms or 0.0),
        )
    emb_norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
    return ResearchFaceNetEvidence(
        status="valid",
        reason="ok_scrfd_5pt_arcface",
        embedding=list(emb),
        embed_norm=emb_norm,
        opencv_confidence=None,
        opencv_has_eyes=None,
        opencv_facial_area=facial_meta,
        crop_mean=crop_mean,
        crop_std=crop_std,
        inference_ms=float(ms or 0.0),
    )


def nearest_gallery_cosine(
    embedding: list[float] | np.ndarray,
    enrollment_index: dict[str, Any],
) -> tuple[str | None, float | None]:
    """Nearest gallery identity by min cosine distance."""
    query = l2_normalize(np.asarray(embedding, dtype=np.float64))
    matrices: dict[str, np.ndarray] = enrollment_index.get("matrices") or {}
    best_id: str | None = None
    best_d = float("inf")
    for ident_id, mat in matrices.items():
        d = float(1.0 - np.max(mat @ query))
        if d < best_d:
            best_d, best_id = d, str(ident_id)
    if best_id is None:
        return None, None
    return best_id, best_d


IdentityBackendName = Literal["arcface", "facenet"]