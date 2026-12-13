"""Offline SCRFD-align + FaceNet at |yaw| beyond DEFAULT 0.55 (research).

Does NOT change the active embed yaw gate. Reports genuine vs impostor L2
with the gate disabled so threshold policy can be informed by both classes.

  .\\.venv_auth\\Scripts\\python.exe bench_yaw_beyond_threshold.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from challenge1_pose import pose_from_landmarks
from face_bridge import load_face_detector_module
from facenet_backends import OnnxFaceNetForward
from facenet_identity import MATCH_THRESHOLD, load_enrollments, match_identity
from research_facenet_scrfd_align import (
    DEFAULT_MAX_ABS_YAW_FOR_EMBED,
    embed_with_scrfd_align,
)

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "data" / "facenet_diag_captures"
PROPOSED = (
    ROOT / "data" / "identity_calibration" / "enrollments_proposed_scrfd_align.json"
)
OUT = ROOT / "data" / "identity_calibration" / "facenet_yaw_beyond_055_bench.json"


def _bucket(yaw: float) -> str:
    a = abs(yaw)
    if a < 0.55:
        return "under_055"
    if a < 0.70:
        return "055_070"
    if a < 0.90:
        return "070_090"
    return "ge_090"


def main() -> int:
    if not PROPOSED.is_file():
        print(f"[FAIL] missing {PROPOSED}", file=sys.stderr)
        return 2
    db = load_enrollments(PROPOSED)
    det = load_face_detector_module().FaceDetector()
    onnx = OnnxFaceNetForward()
    onnx.warm_up()

    # Genuine: latest high-yaw DENY windows + earlier three-quarter ACCEPT-range.
    patterns = [
        ("genuine", "2026-10-27T1920*_w3_*_frame.jpg"),
        ("genuine", "2026-10-27T1920*_w4_*_frame.jpg"),
        ("genuine", "2026-10-27T1754*_w1_*_frame.jpg"),
        ("genuine", "2026-10-27T1754*_w5_*_frame.jpg"),
        ("genuine", "2026-10-27T1754*_w6_*_frame.jpg"),
        ("impostor", "2026-10-27T1407*_w2_*_frame.jpg"),
        ("impostor", "2026-10-27T1408*_w6_*_frame.jpg"),
    ]
    paths: list[tuple[str, Path]] = []
    for kind, pat in patterns:
        found = sorted(CAPTURES.glob(pat))
        step = max(1, len(found) // 10)
        for p in found[::step][:12]:
            paths.append((kind, p))

    rows = []
    for kind, path in paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        d = det.detect(img)
        if d.face_count != 1 or not d.faces:
            continue
        f0 = d.faces[0]
        pose = pose_from_landmarks(f0.landmarks)
        yaw = float(pose.yaw) if pose else None
        if yaw is None:
            continue
        # Gate ON (production research default)
        emb_gated, al_g, _, err_g = embed_with_scrfd_align(
            img, f0.landmarks, onnx_fwd=onnx, max_abs_yaw=DEFAULT_MAX_ABS_YAW_FOR_EMBED
        )
        # Gate OFF (offline only)
        emb_open, al_o, _, err_o = embed_with_scrfd_align(
            img, f0.landmarks, onnx_fwd=onnx, max_abs_yaw=10.0
        )
        row = {
            "path": str(path),
            "kind": kind,
            "yaw": yaw,
            "yaw_sign": "pos" if yaw >= 0 else "neg",
            "bucket": _bucket(yaw),
            "gated_ok": emb_gated is not None,
            "gated_reason": err_g or al_g.reason,
            "open_ok": emb_open is not None,
            "open_reason": err_o or al_o.reason,
        }
        if emb_open is not None:
            m = match_identity(emb_open, db, threshold=MATCH_THRESHOLD)
            row["open_l2"] = m.best_distance
            row["open_match"] = bool(m.recognized)
            row["open_cand"] = m.best_identity_candidate or m.identity
        rows.append(row)
        print(
            f"[{kind}] yaw={yaw:+.3f} gated={row['gated_ok']} "
            f"open={row['open_ok']} l2={row.get('open_l2')} match={row.get('open_match')}"
        )

    summary: dict = {}
    for kind in ("genuine", "impostor"):
        for bucket in ("under_055", "055_070", "070_090", "ge_090"):
            subset = [r for r in rows if r["kind"] == kind and r["bucket"] == bucket]
            if not subset:
                continue
            open_ok = [r for r in subset if r.get("open_ok")]
            l2s = [float(r["open_l2"]) for r in open_ok if r.get("open_l2") is not None]
            matches = sum(1 for r in open_ok if r.get("open_match"))
            gated_ok = sum(1 for r in subset if r.get("gated_ok"))
            key = f"{kind}/{bucket}"
            summary[key] = {
                "n": len(subset),
                "gated_ok": gated_ok,
                "open_ok": len(open_ok),
                "open_match": matches,
                "open_l2_mean": float(np.mean(l2s)) if l2s else None,
                "open_l2_min": float(np.min(l2s)) if l2s else None,
                "open_l2_max": float(np.max(l2s)) if l2s else None,
                "impostor_match_rate_if_gate_raised": (
                    matches / len(open_ok) if kind == "impostor" and open_ok else None
                ),
            }

    # Left/right sign split for |yaw| in 0.40–0.90 where asymmetry matters.
    asym = {}
    for sign in ("pos", "neg"):
        subset = [
            r
            for r in rows
            if r["kind"] == "genuine"
            and r["yaw_sign"] == sign
            and 0.40 <= abs(float(r["yaw"])) <= 0.90
        ]
        open_ok = [r for r in subset if r.get("open_ok") and r.get("open_l2") is not None]
        asym[sign] = {
            "n": len(subset),
            "open_ok": len(open_ok),
            "open_match": sum(1 for r in open_ok if r.get("open_match")),
            "l2_mean": float(np.mean([r["open_l2"] for r in open_ok])) if open_ok else None,
            "yaw_abs_mean": (
                float(np.mean([abs(r["yaw"]) for r in subset])) if subset else None
            ),
        }

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "active_max_abs_yaw_for_embed": DEFAULT_MAX_ABS_YAW_FOR_EMBED,
        "match_threshold": MATCH_THRESHOLD,
        "note": (
            "open_* uses max_abs_yaw=10 offline only; active gate stays 0.55. "
            "Do not raise the live gate from genuine-only improvements."
        ),
        "summary": summary,
        "left_right_asymmetry_genuine_040_090": asym,
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "asymmetry": asym}, indent=2))
    print(f"[OK] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
