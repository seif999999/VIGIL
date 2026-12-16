"""Build ``arcface_embeddings`` for one identity from robot_eval attempt frames."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2

from arcface_identity import ArcFaceIdentity, EMBEDDING_DIM, MODEL_NAME, cosine_distance
from face_bridge import load_face_detector_module
from live_enrollment import DEFAULT_LIVE_ENROLLMENTS_PATH, load_live_enrollments, save_enrollments
from replay_rule_sets import corrected_labels, parse_label_corrections

CHALLENGE_PHASES = frozenset(
    {
        "AWAITING_CHALLENGE1",
        "CHALLENGE1_RUNNING",
        "RECENTERING_POST_C1",
        "COLLECTING_POST_C1_PAD",
        "AWAITING_CHALLENGE2",
        "CHALLENGE2_RUNNING",
    }
)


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


def _labels_ok(
    meta: dict,
    attempt_id: str,
    corrections: dict,
    *,
    want_label: str,
    want_participant: str,
) -> bool:
    scen, _atk, part = corrected_labels(meta, attempt_id, corrections)
    if scen.upper() != want_label.upper():
        return False
    if want_participant and part.lower() != want_participant.lower():
        return False
    return True


def _frame_candidates(
    record_dir: Path,
    *,
    phase: str,
    max_abs_yaw: float,
) -> list[dict]:
    pf = record_dir / "per_frame.jsonl"
    if not pf.is_file():
        return []
    rows: list[dict] = []
    for line in pf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("face_decision") != "FACE_OK":
            continue
        if str(row.get("phase") or "") != phase:
            continue
        if row.get("phase") in CHALLENGE_PHASES:
            continue
        yaw = row.get("yaw")
        if yaw is None or abs(float(yaw)) > max_abs_yaw:
            continue
        if not row.get("bbox"):
            continue
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity", required=True, help="Gallery identity key to update")
    p.add_argument(
        "--records",
        nargs="+",
        type=Path,
        required=True,
        help="Attempt folders or parent records/ directories",
    )
    p.add_argument("--labels", default="REAL", help="scenario_label filter")
    p.add_argument("--participant", default="", help="participant filter (optional)")
    p.add_argument("--phase", default="COLLECTING_PAD", help="per_frame phase filter")
    p.add_argument("--max-frames", type=int, default=30)
    p.add_argument(
        "--min-abs-yaw-free",
        type=float,
        default=0.10,
        help="Require abs(yaw) < this (frontal proxy)",
    )
    p.add_argument(
        "--gallery",
        type=Path,
        default=DEFAULT_LIVE_ENROLLMENTS_PATH,
        help="enrollments_live.json path",
    )
    p.add_argument("--corrections", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    corrections = parse_label_corrections(args.corrections)
    arcface = ArcFaceIdentity()
    arcface.warm_up()
    detector = load_face_detector_module().FaceDetector()

    picked: list[tuple[str, int, list[float], str]] = []
    seen_emb_keys: set[tuple[float, ...]] = set()

    for record_dir in _attempt_dirs(args.records):
        meta = json.loads((record_dir / "meta.json").read_text(encoding="utf-8"))
        attempt_id = str(meta.get("session_id") or record_dir.name)
        if not _labels_ok(
            meta,
            attempt_id,
            corrections,
            want_label=args.labels,
            want_participant=args.participant,
        ):
            continue
        cands = _frame_candidates(
            record_dir, phase=str(args.phase), max_abs_yaw=float(args.min_abs_yaw_free)
        )
        if not cands:
            continue
        step = max(1, len(cands) // max(1, min(3, args.max_frames)))
        for row in cands[::step]:
            if len(picked) >= int(args.max_frames):
                break
            idx = int(row["frame_idx"])
            img_path = record_dir / "frames" / f"{idx:06d}.jpg"
            if not img_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            det = detector.detect(img)
            if det.face_count != 1:
                continue
            lm = det.faces[0].landmarks
            emb, _ms, err = arcface.embed(img, lm, max_abs_yaw=float(args.min_abs_yaw_free))
            if emb is None or err:
                continue
            key = tuple(round(x, 4) for x in emb[:8])
            if key in seen_emb_keys:
                continue
            for prev in picked:
                if cosine_distance(emb, prev[2]) < 0.05:
                    break
            else:
                seen_emb_keys.add(key)
                prov = f"{record_dir.name}/frames/{idx:06d}.jpg"
                picked.append((attempt_id, idx, list(emb), prov))
                print(f"[pick] {prov} yaw={float(row.get('yaw') or 0):.4f}")
        if len(picked) >= int(args.max_frames):
            break

    if not picked:
        print("[FAIL] No frames selected", file=sys.stderr)
        return 1

    print(f"[INFO] Selected {len(picked)} embeddings for {args.identity!r}")
    if args.dry_run:
        return 0

    db = load_live_enrollments(args.gallery)
    identities = db.setdefault("identities", {})
    if args.identity not in identities:
        raise SystemExit(f"Identity {args.identity!r} not in gallery {args.gallery}")
    rec = copy.deepcopy(identities[args.identity])
    existing = list(rec.get("arcface_embeddings") or [])
    for _aid, _idx, emb, prov in picked:
        if len(emb) != EMBEDDING_DIM:
            raise SystemExit(f"bad dim {len(emb)} from {prov}")
        existing.append(emb)
    rec["arcface_embeddings"] = existing
    identities[args.identity] = rec
    db["arcface_model"] = MODEL_NAME
    save_enrollments(db, args.gallery)
    print(f"[OK] Wrote {len(picked)} arcface embeddings -> {args.gallery}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())