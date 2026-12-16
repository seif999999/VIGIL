"""Per-frame ArcFace cosine distances to gallery (calibration dump, no auth decisions)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from arcface_identity import ArcFaceIdentity, build_arcface_enrollment_index, match_arcface_identity
from face_bridge import load_face_detector_module
from live_enrollment import DEFAULT_LIVE_ENROLLMENTS_PATH, load_live_enrollments
from replay_rule_sets import corrected_labels, infer_day, parse_label_corrections

PRE_CHALLENGE_PHASES = frozenset({"COLLECTING_PAD"})
POST_PAD_PHASES = frozenset({"COLLECTING_POST_C1_PAD"})
CHALLENGE_PHASES = frozenset(
    {
        "AWAITING_CHALLENGE1",
        "CHALLENGE1_RUNNING",
        "RECENTERING_POST_C1",
        "AWAITING_CHALLENGE2",
        "CHALLENGE2_RUNNING",
    }
)


def _phase_group(phase: str) -> str:
    p = str(phase or "")
    if p in PRE_CHALLENGE_PHASES:
        return "pre_challenge_pad"
    if p in CHALLENGE_PHASES:
        return "challenge"
    if p in POST_PAD_PHASES:
        return "post_challenge_pad"
    return "other"


def _attempt_dirs(inputs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for raw in inputs:
        path = raw.expanduser().resolve()
        if (path / "meta.json").is_file():
            out.append(path)
        elif path.is_dir():
            out.extend(sorted(p for p in path.iterdir() if (p / "meta.json").is_file()))
        else:
            raise ValueError(f"Not a record folder: {path}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", nargs="+", type=Path, required=True)
    p.add_argument("--gallery", type=Path, default=DEFAULT_LIVE_ENROLLMENTS_PATH)
    p.add_argument("--corrections", type=Path, nargs="*", default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    corrections: dict = {}
    for cpath in args.corrections or []:
        corrections.update(parse_label_corrections(cpath))

    db = load_live_enrollments(args.gallery)
    index = build_arcface_enrollment_index(db)
    arcface = ArcFaceIdentity()
    arcface.warm_up()
    detector = load_face_detector_module().FaceDetector()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = args.out_dir / "arcface_frame_scores.csv"
    summary_path = args.out_dir / "arcface_attempt_phase_summary.csv"

    frame_fields = [
        "attempt_id",
        "day",
        "frame_idx",
        "phase",
        "phase_group",
        "c1_instruction",
        "yaw",
        "pitch",
        "nearest_id",
        "dist",
        "scenario_label",
        "attack_type",
        "participant",
    ]
    summary_fields = [
        "attempt_id",
        "day",
        "phase_group",
        "n_frames",
        "dist_min",
        "dist_median",
        "dist_max",
        "scenario_label",
        "attack_type",
        "participant",
    ]

    by_attempt_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    meta_by_attempt: dict[str, dict] = {}

    with frame_path.open("w", encoding="utf-8", newline="") as ff:
        writer = csv.DictWriter(ff, fieldnames=frame_fields)
        writer.writeheader()
        for record_dir in _attempt_dirs(args.records):
            meta = json.loads((record_dir / "meta.json").read_text(encoding="utf-8"))
            attempt_id = str(meta.get("session_id") or record_dir.name)
            day = infer_day(record_dir, meta)
            scen, atk, part = corrected_labels(meta, attempt_id, corrections, day=day)
            meta_by_attempt[attempt_id] = {
                "scenario_label": scen,
                "attack_type": atk,
                "participant": part,
                "day": day,
            }
            pf = record_dir / "per_frame.jsonl"
            if not pf.is_file():
                continue
            for line in pf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("face_decision") != "FACE_OK":
                    continue
                idx = int(row.get("frame_idx", -1))
                img_path = record_dir / "frames" / f"{idx:06d}.jpg"
                if not img_path.is_file():
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                det = detector.detect(img)
                if det.face_count != 1:
                    continue
                emb, _ms, err = arcface.embed(img, det.faces[0].landmarks)
                if emb is None or err:
                    continue
                m = match_arcface_identity(emb, db, enrollment_index=index)
                dist = m.best_distance
                nearest = m.best_identity_candidate
                phase = str(row.get("phase") or "")
                pg = _phase_group(phase)
                if dist is not None:
                    by_attempt_group[(attempt_id, pg)].append(float(dist))
                writer.writerow(
                    {
                        "attempt_id": attempt_id,
                        "day": day,
                        "frame_idx": idx,
                        "phase": phase,
                        "phase_group": pg,
                        "c1_instruction": row.get("c1_instruction") or "",
                        "yaw": row.get("yaw", ""),
                        "pitch": row.get("pitch", ""),
                        "nearest_id": nearest or "",
                        "dist": f"{dist:.6f}" if dist is not None else "",
                        "scenario_label": scen,
                        "attack_type": atk,
                        "participant": part,
                    }
                )

    with summary_path.open("w", encoding="utf-8", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=summary_fields)
        sw.writeheader()
        for (attempt_id, pg), dists in sorted(by_attempt_group.items()):
            meta = meta_by_attempt.get(attempt_id, {})
            sw.writerow(
                {
                    "attempt_id": attempt_id,
                    "day": meta.get("day", ""),
                    "phase_group": pg,
                    "n_frames": len(dists),
                    "dist_min": f"{min(dists):.6f}" if dists else "",
                    "dist_median": f"{statistics.median(dists):.6f}" if dists else "",
                    "dist_max": f"{max(dists):.6f}" if dists else "",
                    "scenario_label": meta.get("scenario_label", ""),
                    "attack_type": meta.get("attack_type", ""),
                    "participant": meta.get("participant", ""),
                }
            )

    print(f"[OK] {frame_path}")
    print(f"[OK] {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())