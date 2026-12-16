"""Identity backend dispatch: ArcFace (default) vs optional FaceNet fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from arcface_identity import (
    ARC_MATCH_MAX,
    ARC_MATCH_THRESHOLD,
    ARC_SAME_FACE_MAX,
    ARC_UNKNOWN_MIN,
    THRESHOLD_STATUS as ARC_THRESHOLD_STATUS,
    ArcFaceIdentity,
    build_arcface_enrollment_index,
    evaluate_research_arcface_evidence_scrfd,
    match_arcface_identity,
    nearest_gallery_cosine,
)
from facenet_identity import (
    MATCH_THRESHOLD,
    MATCH_THRESHOLD_STATUS,
    IdentityMatch,
    build_enrollment_index,
    match_identity,
)
from research_e2e_decision import IDENTITY_CONFIDENT_MATCH_L2
from research_facenet_evidence import ResearchFaceNetEvidence
from research_rule_sets import SAME_FACE_L2_MAX

IdentityBackend = Literal["arcface", "facenet"]
_BACKEND_ENV = "VIGIL_IDENTITY_BACKEND"


@dataclass(frozen=True)
class IdentityThresholds:
    backend: IdentityBackend
    match_threshold: float
    confident_match_max: float
    same_face_max: float
    threshold_status: str
    metric: Literal["cosine", "l2"]

    @staticmethod
    def for_backend(backend: IdentityBackend) -> IdentityThresholds:
        if backend == "facenet":
            return IdentityThresholds(
                backend="facenet",
                match_threshold=MATCH_THRESHOLD,
                confident_match_max=IDENTITY_CONFIDENT_MATCH_L2,
                same_face_max=SAME_FACE_L2_MAX,
                threshold_status=MATCH_THRESHOLD_STATUS,
                metric="l2",
            )
        return IdentityThresholds(
            backend="arcface",
            match_threshold=ARC_MATCH_THRESHOLD,
            confident_match_max=ARC_MATCH_MAX,
            same_face_max=ARC_SAME_FACE_MAX,
            threshold_status=ARC_THRESHOLD_STATUS,
            metric="cosine",
        )


def normalize_identity_backend(value: str | None, *, default: str = "arcface") -> IdentityBackend:
    raw = (value or os.environ.get(_BACKEND_ENV) or default).strip().lower()
    if raw not in ("arcface", "facenet"):
        raise ValueError(
            f"identity backend must be 'arcface' or 'facenet' (got {value!r})"
        )
    return raw  # type: ignore[return-value]


def build_identity_enrollment_index(
    enrollments: dict[str, Any],
    backend: IdentityBackend,
) -> dict[str, Any]:
    if backend == "facenet":
        return build_enrollment_index(enrollments)
    return build_arcface_enrollment_index(enrollments)


def match_identity_backend(
    embedding: list[float],
    enrollments: dict[str, Any],
    *,
    backend: IdentityBackend,
    threshold: float | None = None,
    enrollment_index: dict[str, Any] | None = None,
) -> IdentityMatch:
    th = IdentityThresholds.for_backend(backend)
    t = float(threshold if threshold is not None else th.match_threshold)
    if backend == "facenet":
        return match_identity(
            embedding,
            enrollments,
            threshold=t,
            enrollment_index=enrollment_index,
        )
    return match_arcface_identity(
        embedding,
        enrollments,
        threshold=t,
        enrollment_index=enrollment_index,
    )


def evaluate_research_identity_evidence_scrfd(
    frame_bgr: Any,
    landmarks: Any,
    *,
    backend: IdentityBackend,
    facenet_onnx_fwd: Any = None,
    arcface: ArcFaceIdentity | None = None,
    min_query_embed_norm: float = 2.0,
) -> ResearchFaceNetEvidence:
    if backend == "facenet":
        from research_facenet_evidence import evaluate_research_facenet_evidence_scrfd

        assert facenet_onnx_fwd is not None
        return evaluate_research_facenet_evidence_scrfd(
            frame_bgr,
            landmarks,
            onnx_fwd=facenet_onnx_fwd,
            min_query_embed_norm=min_query_embed_norm,
        )
    assert arcface is not None
    return evaluate_research_arcface_evidence_scrfd(
        frame_bgr, landmarks, arcface=arcface
    )


def gallery_matrices_for_backend(
    enrollment_index: dict[str, Any] | None,
    enrollments: dict[str, Any] | None,
    expected_identity: str | None,
    backend: IdentityBackend,
) -> dict[str, Any]:
    """Same-face gallery matrices for C1 rule sets."""
    from research_rule_sets import gallery_matrices_for_same_face

    if backend == "facenet":
        return gallery_matrices_for_same_face(
            enrollment_index, enrollments, expected_identity
        )
    # ArcFace: frontal + turned_arcface_embeddings when present.
    import numpy as np

    base: dict[str, np.ndarray] = {}
    for ident, mat in ((enrollment_index or {}).get("matrices") or {}).items():
        base[str(ident)] = np.asarray(mat, dtype=np.float64)
    if not expected_identity:
        return base
    exp = str(expected_identity)
    rec = ((enrollments or {}).get("identities") or {}).get(exp) or {}
    extras: list[np.ndarray] = []
    turned = rec.get("turned_arcface_embeddings") or {}
    for side in ("left", "right"):
        for row in turned.get(side) or []:
            extras.append(np.asarray(row, dtype=np.float64).reshape(-1))
    if not extras:
        return base
    if exp in base:
        merged = np.vstack([base[exp], *extras])
    else:
        merged = np.vstack(extras)
    out = dict(base)
    out[exp] = merged
    return out


def nearest_gallery_for_backend(
    embedding: list[float],
    enrollment_index: dict[str, Any],
    backend: IdentityBackend,
) -> tuple[str | None, float | None]:
    if backend == "arcface":
        return nearest_gallery_cosine(embedding, enrollment_index)
    from research_facenet_diag import nearest_gallery_hit

    hit = nearest_gallery_hit(embedding, enrollment_index)
    return hit.identity_id, hit.distance


def identity_gallery_embedding_count(
    db: dict[str, Any],
    identity: str,
    backend: IdentityBackend,
) -> int:
    from facenet_identity import identity_embedding_count

    if backend == "facenet":
        return identity_embedding_count(db, identity)
    rec = (db.get("identities") or {}).get(identity) or {}
    return len(rec.get("arcface_embeddings") or [])


def identity_backend_from_meta(meta: dict[str, Any] | None) -> IdentityBackend | None:
    if not meta:
        return None
    raw = meta.get("identity_backend")
    if raw is None or str(raw).strip() == "":
        return None
    return normalize_identity_backend(str(raw))