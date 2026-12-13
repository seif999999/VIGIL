"""Research-only FaceNet preprocess via SCRFD 5-point landmark alignment.

Replaces the fragile path:
  SCRFD bbox crop → DeepFace OpenCV ``extract_faces`` redetect → align/resize

with a single-detector path:
  full-frame SCRFD landmarks → similarity warp to FaceNet 160×160 → /255

Preserves FaceNet-128 ONNX input contract used by DeepFace Facenet:
  shape (1,160,160,3) float32 in approximately [0, 1] (``normalization=base``).

Does NOT modify production ``facenet_backends.preprocess_facenet_input``,
enrollments.json, or MATCH_THRESHOLD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from challenge1_pose import pose_from_landmarks

# InsightFace ArcFace 5-point template (112×112), scaled to FaceNet 160×160.
# Order matches SCRFD / InsightFace: L-eye, R-eye, nose, L-mouth, R-mouth.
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
FACENET_5PT_TMPL_160 = _ARC_112 * (160.0 / 112.0)

FACENET_INPUT_HW = (160, 160)

# Pose / landmark quality for embedding (NOT FaceNet L2 thresholds).
DEFAULT_MIN_INTEROCULAR_PX = 12.0
# Allows three-quarter; rejects near-profile where OpenCV also fails hard.
# EMPIRICAL_UNVALIDATED — tune on physical side-angle tests.
DEFAULT_MAX_ABS_YAW_FOR_EMBED = 0.55


def reason_is_unsupported_pose(reason: str | None) -> bool:
    """True for recoverable pose/landmark gaps (FACE CAMERA), not identity MATCH.

    Physical 2026-10-27 w#8: extreme profile → SCRFD places both eyes nearly on
    the same pixel (iod≈1–4px vs ~100px frontal) → ``interocular_too_small``.
    That is the same failure family as ``extreme_yaw_for_embed`` (w#2/#4/#9),
    not a wrong threshold or swapped landmark-order bug. Do not lower the iod
    floor or raise the yaw gate based on genuine-only pressure.
    """
    r = str(reason or "")
    return (
        "extreme_yaw" in r
        or "interocular_too_small" in r
        or r.startswith("bad_iod")
        or "collapsed_eye" in r
        or "pose_from_landmarks_failed" in r
    )


AlignStatus = Literal[
    "ok",
    "bad_landmarks",
    "bad_iod",
    "extreme_yaw",
    "affine_failed",
    "aligned_blank",
]


@dataclass(frozen=True)
class ScrfdAlignResult:
    status: AlignStatus
    reason: str
    aligned_bgr: np.ndarray | None  # uint8 HxWx3 at 160x160
    batch: np.ndarray | None  # float32 (1,160,160,3) in [0,1]
    yaw: float | None
    pitch: float | None
    interocular: float | None

    @property
    def usable(self) -> bool:
        return self.status == "ok" and self.batch is not None


def landmarks_array(landmarks: Any) -> np.ndarray | None:
    if landmarks is None:
        return None
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.shape != (5, 2) or not np.isfinite(arr).all():
        return None
    return arr


def scrfd_landmarks_usable(
    landmarks: Any,
    *,
    min_interocular_px: float = DEFAULT_MIN_INTEROCULAR_PX,
    max_abs_yaw: float = DEFAULT_MAX_ABS_YAW_FOR_EMBED,
) -> tuple[bool, str, float | None, float | None, float | None]:
    """Fail-closed landmark quality gate (pose/geometry, not L2)."""
    arr = landmarks_array(landmarks)
    if arr is None:
        return False, "landmarks_missing_or_bad_shape", None, None, None
    pose = pose_from_landmarks(arr)
    if pose is None:
        return False, "pose_from_landmarks_failed", None, None, None
    if pose.interocular < float(min_interocular_px):
        return (
            False,
            f"interocular_too_small:{pose.interocular:.2f}<{min_interocular_px}",
            pose.yaw,
            pose.pitch,
            pose.interocular,
        )
    if abs(pose.yaw) > float(max_abs_yaw):
        return (
            False,
            f"extreme_yaw_for_embed:{pose.yaw:.3f}",
            pose.yaw,
            pose.pitch,
            pose.interocular,
        )
    return True, "ok", pose.yaw, pose.pitch, pose.interocular


def align_bgr_scrfd_5pt(
    image_bgr: np.ndarray,
    landmarks: Any,
    *,
    min_interocular_px: float = DEFAULT_MIN_INTEROCULAR_PX,
    max_abs_yaw: float = DEFAULT_MAX_ABS_YAW_FOR_EMBED,
) -> ScrfdAlignResult:
    """Warp full-frame BGR with SCRFD 5-pt similarity into FaceNet 160×160."""
    ok, reason, yaw, pitch, iod = scrfd_landmarks_usable(
        landmarks,
        min_interocular_px=min_interocular_px,
        max_abs_yaw=max_abs_yaw,
    )
    if not ok:
        status: AlignStatus = (
            "extreme_yaw"
            if reason.startswith("extreme_yaw")
            else ("bad_iod" if reason.startswith("interocular") else "bad_landmarks")
        )
        return ScrfdAlignResult(
            status=status,
            reason=reason,
            aligned_bgr=None,
            batch=None,
            yaw=yaw,
            pitch=pitch,
            interocular=iod,
        )

    arr = landmarks_array(landmarks)
    assert arr is not None
    src = arr.astype(np.float32)
    dst = FACENET_5PT_TMPL_160.astype(np.float32)
    m, _inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if m is None:
        return ScrfdAlignResult(
            status="affine_failed",
            reason="estimateAffinePartial2D_failed",
            aligned_bgr=None,
            batch=None,
            yaw=yaw,
            pitch=pitch,
            interocular=iod,
        )

    h, w = FACENET_INPUT_HW
    aligned = cv2.warpAffine(
        image_bgr,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    std = float(np.std(aligned))
    if std < 1.0:
        return ScrfdAlignResult(
            status="aligned_blank",
            reason=f"aligned_near_uniform:std={std:.4f}",
            aligned_bgr=aligned,
            batch=None,
            yaw=yaw,
            pitch=pitch,
            interocular=iod,
        )

    # Match DeepFace Facenet ``normalization=base``: float32 /255, NHWC batch.
    batch = aligned.astype(np.float32)
    if batch.max() > 1.0:
        batch = batch / 255.0
    batch = np.expand_dims(batch, axis=0)
    return ScrfdAlignResult(
        status="ok",
        reason="ok",
        aligned_bgr=aligned,
        batch=np.ascontiguousarray(batch, dtype=np.float32),
        yaw=yaw,
        pitch=pitch,
        interocular=iod,
    )


def embed_with_scrfd_align(
    image_bgr: np.ndarray,
    landmarks: Any,
    *,
    onnx_fwd: Any,
    min_interocular_px: float = DEFAULT_MIN_INTEROCULAR_PX,
    max_abs_yaw: float = DEFAULT_MAX_ABS_YAW_FOR_EMBED,
) -> tuple[list[float] | None, ScrfdAlignResult, float, str | None]:
    """Align → ONNX forward. Returns (embedding, align_result, forward_ms, error)."""
    import time

    aligned = align_bgr_scrfd_5pt(
        image_bgr,
        landmarks,
        min_interocular_px=min_interocular_px,
        max_abs_yaw=max_abs_yaw,
    )
    if not aligned.usable or aligned.batch is None:
        return None, aligned, 0.0, aligned.reason
    t0 = time.perf_counter()
    try:
        emb, fwd_ms = onnx_fwd.forward(aligned.batch)
    except Exception as exc:  # noqa: BLE001
        return None, aligned, 0.0, f"{type(exc).__name__}: {exc}"
    # forward() already returns ms; keep wall for callers that prefer total.
    _ = (time.perf_counter() - t0) * 1000.0
    return list(emb), aligned, float(fwd_ms), None
