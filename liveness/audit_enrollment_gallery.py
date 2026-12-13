"""Audit FaceNet enrollment embeddings (research; does not modify enrollments.json).

Writes:
  - data/identity_calibration/enrollment_gallery_audit.json
  - data/identity_calibration/enrollments_proposed_clean.json  (proposal only)

Usage:
  .\\.venv_auth\\Scripts\\python.exe audit_enrollment_gallery.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from facenet_identity import (
    DEFAULT_ENROLLMENT_PATH,
    FaceNetIdentity,
    MATCH_THRESHOLD,
    MATCH_THRESHOLD_STATUS,
    build_enrollment_index,
    load_enrollments,
)
from research_facenet_diag import opencv_extract_diag
from research_facenet_evidence import crop_is_usable, deepface_extract_is_usable

OUT_DIR = Path(__file__).resolve().parent / "data" / "identity_calibration"
AUDIT_PATH = OUT_DIR / "enrollment_gallery_audit.json"
PROPOSED_PATH = OUT_DIR / "enrollments_proposed_clean.json"


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def audit_identity(
    identity_id: str,
    rec: dict[str, Any],
    facenet: FaceNetIdentity,
) -> dict[str, Any]:
    embeds = rec.get("embeddings") or []
    sources = rec.get("source_images") or []
    fps = rec.get("image_fingerprints") or []
    rows: list[dict[str, Any]] = []
    keep_indices: list[int] = []

    for i, emb in enumerate(embeds):
        vec = np.asarray(emb, dtype=np.float64)
        norm = float(np.linalg.norm(vec)) if vec.size else None
        src = sources[i] if i < len(sources) else None
        fp = fps[i] if i < len(fps) else None
        row: dict[str, Any] = {
            "index": i,
            "stored_embed_norm": norm,
            "source_image": src,
            "fingerprint": fp,
            "source_exists": bool(src and Path(src).is_file()),
            "flags": [],
            "keep_in_proposed_clean": False,
        }
        if norm is not None and norm < 6.0:
            row["flags"].append("stored_low_norm_lt_6")
        if not row["source_exists"]:
            row["flags"].append("missing_source_image")
            rows.append(row)
            continue

        img = cv2.imread(str(src))
        if img is None:
            row["flags"].append("imread_failed")
            rows.append(row)
            continue

        ok_c, c_reason = crop_is_usable(img)
        row["full_image_crop_gate"] = c_reason
        if not ok_c:
            row["flags"].append(f"unusable_image:{c_reason}")

        # Full-image extract (enrollment photos are full frames).
        try:
            ex = opencv_extract_diag(img)
            ok_e, e_reason = deepface_extract_is_usable(ex)
            row["opencv_confidence"] = ex.get("confidence")
            row["opencv_has_eyes"] = ex.get("has_eyes")
            row["opencv_extract_ok"] = ok_e
            row["opencv_extract_reason"] = e_reason
            if not ok_e:
                row["flags"].append(f"opencv_extract_fail:{e_reason}")
        except Exception as exc:  # noqa: BLE001
            row["flags"].append(f"opencv_extract_exc:{type(exc).__name__}")
            ok_e = False

        # Re-embed with enforce_detection=True (strict) and False (legacy enrollment path).
        emb_strict, _, err_s = facenet.embed_bgr(img, enforce_detection=True)
        emb_loose, _, err_l = facenet.embed_bgr(img, enforce_detection=False)
        row["reembed_strict_error"] = err_s
        row["reembed_loose_error"] = err_l
        if emb_strict is not None:
            q = np.asarray(emb_strict, dtype=np.float64)
            row["reembed_strict_norm"] = float(np.linalg.norm(q))
            row["reembed_strict_l2_to_stored"] = float(np.linalg.norm(q - vec))
        else:
            row["flags"].append("strict_face_not_detected")
        if emb_loose is not None:
            q = np.asarray(emb_loose, dtype=np.float64)
            row["reembed_loose_norm"] = float(np.linalg.norm(q))
            row["reembed_loose_l2_to_stored"] = float(np.linalg.norm(q - vec))

        # Proposed-clean keep: reject missing sources, opencv conf<=0 fallback,
        # strict FaceNotDetected, and stored/reembed quality band <6.
        # Missing eye landmarks alone is NOT a drop (common with conf>0).
        hard = {
            "missing_source_image",
            "imread_failed",
            "strict_face_not_detected",
            "stored_low_norm_lt_6",
        }
        flagged_hard = any(
            f in hard
            or f.startswith("unusable_image")
            or f == "opencv_extract_fail:opencv_confidence_le_0_fallback"
            for f in row["flags"]
        )
        strict_n = row.get("reembed_strict_norm")
        keep = (
            not flagged_hard
            and emb_strict is not None
            and strict_n is not None
            and float(strict_n) >= 6.0
            and norm is not None
            and float(norm) >= 6.0
        )
        row["keep_in_proposed_clean"] = bool(keep)
        if keep:
            keep_indices.append(i)
        rows.append(row)

    return {
        "identity_id": identity_id,
        "display_name": rec.get("display_name"),
        "n_embeddings": len(embeds),
        "n_keep_proposed": len(keep_indices),
        "keep_indices": keep_indices,
        "drop_indices": [r["index"] for r in rows if not r["keep_in_proposed_clean"]],
        "rows": rows,
    }


def build_proposed(
    db: dict[str, Any], audits: list[dict[str, Any]]
) -> dict[str, Any]:
    proposed = json.loads(json.dumps(db))  # deep copy via JSON
    proposed["proposed_clean_meta"] = {
        "created_at_utc": _utc(),
        "source_enrollment_path": str(DEFAULT_ENROLLMENT_PATH),
        "match_threshold": MATCH_THRESHOLD,
        "match_threshold_status": MATCH_THRESHOLD_STATUS,
        "note": (
            "PROPOSAL ONLY — not activated. Review before any authorization to "
            "replace enrollments.json. Filtered using opencv extract usability "
            "and strict FaceNet re-detect; not an embedding-norm MATCH gate."
        ),
        "filter_rules": [
            "source image must exist and load",
            "reject DeepFace opencv confidence<=0 whole-image fallback",
            "embed_bgr(enforce_detection=True) must succeed",
            "stored and strict-reembed L2-norms >= 6.0 (quality band, not live MATCH rule)",
            "missing eye landmarks alone does not drop (conf>0 still allowed)",
        ],
    }
    for aud in audits:
        ident = aud["identity_id"]
        keep = set(aud["keep_indices"])
        rec = proposed["identities"][ident]
        embeds = rec.get("embeddings") or []
        sources = rec.get("source_images") or []
        fps = rec.get("image_fingerprints") or []
        rec["embeddings"] = [embeds[i] for i in range(len(embeds)) if i in keep]
        rec["source_images"] = [
            sources[i] for i in range(len(sources)) if i in keep
        ]
        rec["image_fingerprints"] = [
            fps[i] for i in range(len(fps)) if i in keep
        ]
        rec["proposed_from_indices"] = sorted(keep)
        rec["dropped_indices"] = aud["drop_indices"]
    return proposed


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db = load_enrollments(DEFAULT_ENROLLMENT_PATH)
    facenet = FaceNetIdentity(backend="onnx")
    facenet.warm_up()
    audits = []
    for ident_id, rec in (db.get("identities") or {}).items():
        print(f"[AUDIT] identity={ident_id} n={len(rec.get('embeddings') or [])}")
        audits.append(audit_identity(ident_id, rec, facenet))

    report = {
        "created_at_utc": _utc(),
        "enrollment_path": str(DEFAULT_ENROLLMENT_PATH),
        "match_threshold": MATCH_THRESHOLD,
        "match_threshold_status": MATCH_THRESHOLD_STATUS,
        "identities": audits,
        "summary": {
            ident["identity_id"]: {
                "n": ident["n_embeddings"],
                "keep": ident["n_keep_proposed"],
                "drop": ident["drop_indices"],
            }
            for ident in audits
        },
    }
    AUDIT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    proposed = build_proposed(db, audits)
    PROPOSED_PATH.write_text(json.dumps(proposed, indent=2), encoding="utf-8")
    print(f"[OK] wrote {AUDIT_PATH}")
    print(f"[OK] wrote {PROPOSED_PATH} (proposal only; enrollments.json untouched)")
    for ident in audits:
        print(
            f"  {ident['identity_id']}: keep {ident['n_keep_proposed']}/"
            f"{ident['n_embeddings']} drop={ident['drop_indices']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
