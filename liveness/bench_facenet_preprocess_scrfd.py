"""Benchmark OpenCV-redetect vs SCRFD-5pt FaceNet preprocess (research).

Uses saved diag full frames + enrollment photos. Does not overwrite galleries.

  .\\.venv_auth\\Scripts\\python.exe bench_facenet_preprocess_scrfd.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from face_bridge import load_face_detector_module
from facenet_backends import OnnxFaceNetForward, preprocess_facenet_input
from facenet_identity import (
    DEFAULT_ENROLLMENT_PATH,
    MATCH_THRESHOLD,
    load_enrollments,
    match_identity,
)
from research_facenet_evidence import deepface_extract_is_usable
from research_facenet_diag import opencv_extract_diag
from research_facenet_scrfd_align import embed_with_scrfd_align

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "data" / "facenet_diag_captures"
OUT = ROOT / "data" / "identity_calibration" / "facenet_preprocess_scrfd_bench.json"
PROPOSED = (
    ROOT / "data" / "identity_calibration" / "enrollments_proposed_scrfd_align.json"
)


def _pose_bucket(yaw: float | None) -> str:
    if yaw is None:
        return "unknown"
    a = abs(float(yaw))
    if a < 0.12:
        return "frontal"
    if a < 0.55:
        return "three_quarter"
    return "profile"


def _l2_to_gallery(emb: list[float], db: dict, index=None) -> tuple[float | None, str | None]:
    m = match_identity(emb, db, threshold=MATCH_THRESHOLD, enrollment_index=index)
    return m.best_distance, m.best_identity_candidate or m.identity


def _embed_opencv(crop_or_frame: np.ndarray, onnx: OnnxFaceNetForward):
    """Legacy path: DeepFace opencv extract gate + same preprocess as production."""
    extract = opencv_extract_diag(crop_or_frame)
    ok, reason = deepface_extract_is_usable(extract)
    if not ok:
        return None, reason, float(extract.get("confidence") or 0.0)
    try:
        batch, _ = preprocess_facenet_input(crop_or_frame, enforce_detection=False)
        emb, ms = onnx.forward(batch)
        return emb, "ok", float(extract.get("confidence") or 0.0)
    except Exception as exc:  # noqa: BLE001
        return None, f"preprocess_or_forward:{exc}", float(extract.get("confidence") or 0.0)


def main() -> int:
    detector = load_face_detector_module().FaceDetector()
    onnx = OnnxFaceNetForward()
    onnx.warm_up()

    db_legacy = load_enrollments(DEFAULT_ENROLLMENT_PATH)
    db_scrfd = load_enrollments(PROPOSED) if PROPOSED.is_file() else None
    if db_scrfd is None:
        print(f"[WARN] Missing proposed gallery {PROPOSED}; run build_proposed_scrfd_gallery.py")

    # Sample frames from final post-R session + a few enrollment photos.
    samples: list[dict] = []

    # Final session windows of interest
    for pattern, label in [
        ("2026-10-27T1754*_w1_*_frame.jpg", "genuine_frontal_w1"),
        ("2026-10-27T1754*_w3_*_frame.jpg", "genuine_profile_w3"),
        ("2026-10-27T1754*_w4_*_frame.jpg", "genuine_profile_w4"),
        ("2026-10-27T1754*_w5_*_frame.jpg", "genuine_side_w5"),
        ("2026-10-27T1754*_w6_*_frame.jpg", "genuine_side_w6"),
        ("2026-10-27T1755*_w7_*_frame.jpg", "genuine_profile_w7"),
        # Earlier non-enrollee-looking captures (older woman) as impostor proxy.
        ("2026-10-27T1407*_w2_*_frame.jpg", "impostor_proxy_w2"),
        ("2026-10-27T1408*_w6_*_frame.jpg", "impostor_proxy_w6"),
    ]:
        paths = sorted(CAPTURES.glob(pattern))
        # Cap per bucket to keep runtime bounded.
        for p in paths[:: max(1, len(paths) // 8)][:8]:
            samples.append({"path": p, "label": label, "kind": label.split("_")[0]})

    # Enrollment photos (frontal-ish genuine)
    seif_srcs = ((db_legacy.get("identities") or {}).get("Seif") or {}).get(
        "source_images"
    ) or []
    for src in seif_srcs[:10]:
        p = Path(src)
        if p.is_file():
            samples.append({"path": p, "label": "genuine_enroll_photo", "kind": "genuine"})

    rows = []
    for s in samples:
        img = cv2.imread(str(s["path"]))
        if img is None:
            continue
        det = detector.detect(img)
        if det.face_count != 1 or not det.faces:
            rows.append(
                {
                    **s,
                    "path": str(s["path"]),
                    "face_count": det.face_count,
                    "skipped": True,
                }
            )
            continue
        f0 = det.faces[0]
        x1, y1, x2, y2 = map(int, (f0.x1, f0.y1, f0.x2, f0.y2))
        h, w = img.shape[:2]
        crop = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        yaw = None
        try:
            from challenge1_pose import pose_from_landmarks

            pose = pose_from_landmarks(f0.landmarks)
            yaw = pose.yaw if pose else None
        except Exception:  # noqa: BLE001
            pass

        # Legacy: OpenCV on SCRFD crop (matches live research evidence path)
        emb_ocv, reason_ocv, conf = _embed_opencv(crop, onnx)
        # Proposed: SCRFD align on full frame
        emb_scrfd, aligned, _ms, err_s = embed_with_scrfd_align(
            img, f0.landmarks, onnx_fwd=onnx
        )

        row = {
            "path": str(s["path"]),
            "label": s["label"],
            "kind": s["kind"],
            "yaw": yaw,
            "pose_bucket": _pose_bucket(yaw),
            "opencv": {
                "ok": emb_ocv is not None,
                "reason": reason_ocv,
                "confidence": conf,
            },
            "scrfd_align": {
                "ok": emb_scrfd is not None,
                "reason": err_s or aligned.reason,
                "yaw": aligned.yaw,
            },
        }
        if emb_ocv is not None:
            d, cand = _l2_to_gallery(emb_ocv, db_legacy)
            row["opencv"]["l2_legacy_gallery"] = d
            row["opencv"]["cand"] = cand
            row["opencv"]["match_legacy"] = d is not None and d < MATCH_THRESHOLD
        if emb_scrfd is not None:
            d, cand = _l2_to_gallery(emb_scrfd, db_legacy)
            row["scrfd_align"]["l2_legacy_gallery"] = d
            row["scrfd_align"]["cand_legacy_gallery"] = cand
            row["scrfd_align"]["match_legacy_gallery"] = (
                d is not None and d < MATCH_THRESHOLD
            )
            if db_scrfd is not None:
                d2, cand2 = _l2_to_gallery(emb_scrfd, db_scrfd)
                row["scrfd_align"]["l2_proposed_gallery"] = d2
                row["scrfd_align"]["cand_proposed"] = cand2
                row["scrfd_align"]["match_proposed"] = (
                    d2 is not None and d2 < MATCH_THRESHOLD
                )
        rows.append(row)
        print(
            f"[{s['label']}] yaw={yaw} ocv={row['opencv']['ok']} "
            f"scrfd={row['scrfd_align']['ok']} "
            f"ocv_l2={row['opencv'].get('l2_legacy_gallery')} "
            f"scrfd_l2_prop={row['scrfd_align'].get('l2_proposed_gallery')}"
        )

    # Summaries
    summary: dict = defaultdict(lambda: defaultdict(int))
    l2_stats: dict = defaultdict(list)
    for r in rows:
        if r.get("skipped"):
            continue
        b = r["pose_bucket"]
        k = r["kind"]
        summary[f"{k}/{b}"]["n"] += 1
        summary[f"{k}/{b}"]["opencv_ok"] += int(r["opencv"]["ok"])
        summary[f"{k}/{b}"]["scrfd_ok"] += int(r["scrfd_align"]["ok"])
        if r["opencv"].get("match_legacy"):
            summary[f"{k}/{b}"]["opencv_match_legacy"] += 1
        if r["scrfd_align"].get("match_proposed"):
            summary[f"{k}/{b}"]["scrfd_match_proposed"] += 1
        if r["scrfd_align"].get("l2_proposed_gallery") is not None:
            l2_stats[f"{k}/{b}/scrfd_proposed"].append(
                float(r["scrfd_align"]["l2_proposed_gallery"])
            )
        if r["opencv"].get("l2_legacy_gallery") is not None:
            l2_stats[f"{k}/{b}/opencv_legacy"].append(
                float(r["opencv"]["l2_legacy_gallery"])
            )

    l2_summary = {
        k: {
            "n": len(v),
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        }
        for k, v in l2_stats.items()
        if v
    }

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "match_threshold": MATCH_THRESHOLD,
        "n_samples": len(rows),
        "proposed_gallery": str(PROPOSED) if db_scrfd else None,
        "summary_counts": {k: dict(v) for k, v in summary.items()},
        "l2_summary": l2_summary,
        "rows": rows,
        "notes": (
            "opencv = SCRFD-crop + DeepFace OpenCV redetect + FaceNet ONNX; "
            "scrfd_align = SCRFD 5-pt warp → FaceNet ONNX; "
            "proposed gallery required for fair scrfd_align MATCH rates."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary_counts"], indent=2))
    print(json.dumps(report["l2_summary"], indent=2))
    print(f"[OK] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
