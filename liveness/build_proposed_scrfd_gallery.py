"""Re-embed enrollment source photos with SCRFD 5-pt FaceNet preprocess.

Writes a *separate* proposed gallery — never overwrites enrollments.json.

  .\\.venv_auth\\Scripts\\python.exe build_proposed_scrfd_gallery.py

Output: data/identity_calibration/enrollments_proposed_scrfd_align.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from face_bridge import load_face_detector_module
from facenet_backends import OnnxFaceNetForward
from facenet_identity import DEFAULT_ENROLLMENT_PATH, load_enrollments
from research_facenet_scrfd_align import embed_with_scrfd_align

OUT_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "identity_calibration"
    / "enrollments_proposed_scrfd_align.json"
)
REPORT_PATH = OUT_PATH.with_name("enrollments_proposed_scrfd_align_report.json")


def main() -> int:
    src_db = load_enrollments(DEFAULT_ENROLLMENT_PATH)
    detector = load_face_detector_module().FaceDetector()
    onnx = OnnxFaceNetForward()
    onnx.warm_up()

    out_ids: dict = {}
    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_enrollment": str(DEFAULT_ENROLLMENT_PATH),
        "preprocess": "scrfd_5pt_align_facenet160",
        "identities": {},
    }

    for ident_id, rec in (src_db.get("identities") or {}).items():
        sources = list(rec.get("source_images") or [])
        embeds_old = list(rec.get("embeddings") or [])
        new_embeds: list[list[float]] = []
        new_sources: list[str] = []
        rows = []
        for i, src in enumerate(sources):
            p = Path(src)
            row = {"index": i, "source": src, "status": "pending"}
            if not p.is_file():
                row["status"] = "missing_file"
                rows.append(row)
                continue
            img = cv2.imread(str(p))
            if img is None:
                row["status"] = "imread_failed"
                rows.append(row)
                continue
            det = detector.detect(img)
            if det.face_count != 1 or not det.faces:
                row["status"] = f"face_count={det.face_count}"
                rows.append(row)
                continue
            f0 = det.faces[0]
            emb, aligned, ms, err = embed_with_scrfd_align(
                img, f0.landmarks, onnx_fwd=onnx
            )
            if emb is None or err:
                row["status"] = f"align_or_embed_failed:{err}"
                row["yaw"] = aligned.yaw
                rows.append(row)
                continue
            norm = float(np.linalg.norm(np.asarray(emb, dtype=np.float64)))
            new_embeds.append(emb)
            new_sources.append(src)
            row.update(
                {
                    "status": "ok",
                    "embed_norm": norm,
                    "yaw": aligned.yaw,
                    "pitch": aligned.pitch,
                    "interocular": aligned.interocular,
                    "forward_ms": ms,
                }
            )
            rows.append(row)

        out_ids[ident_id] = {
            "display_name": rec.get("display_name") or ident_id,
            "embeddings": new_embeds,
            "source_images": new_sources,
            "preprocess": "scrfd_5pt_align_facenet160",
            "notes": (
                "Research proposed gallery. Re-embedded from source photos with "
                "SCRFD landmark alignment. Does not replace enrollments.json."
            ),
        }
        report["identities"][ident_id] = {
            "n_source": len(sources),
            "n_old_embeddings": len(embeds_old),
            "n_new_embeddings": len(new_embeds),
            "rows": rows,
        }
        print(
            f"[GALLERY] {ident_id}: {len(new_embeds)}/{len(sources)} re-embedded "
            f"(old={len(embeds_old)})"
        )

    payload = {
        "version": 1,
        "embedding_dim": 128,
        "match_threshold": 9.0,
        "match_threshold_status": "UNVALIDATED_FRIEND_THRESHOLD",
        "preprocess": "scrfd_5pt_align_facenet160",
        "created_utc": report["created_utc"],
        "identities": out_ids,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] wrote {OUT_PATH}")
    print(f"[OK] wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
