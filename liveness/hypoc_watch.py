"""Read-only side window: Hyp-OC (OULU, 0-255 input) verdict for each finished robot attempt.

Does not touch the live system. Polls the session log; for each new attempt scores every
4th recorded face frame with Hyp-OC and prints the full-system verdict:
  S1 passive  : Hyp-OC median >= T_REAL and identity L2 < 9
  S2 random   : same, AND the recorded head-turn challenge passed
  S3 voice    : same, AND the recorded voice challenge passed
T_REAL = 0.157 frozen from 12-07 (1/10 genuine rejected there).
"""
import argparse, json, statistics as st, sys, time
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pad_extra_models import ExtraPAD

T_REAL, L2_MAX = 0.157, 9.0


def score(rec, model, step=4):
    rows = [json.loads(l) for l in open(rec / 'per_frame.jsonl', encoding='utf-8')]
    rows = [r for r in rows if r.get('bbox')][::step]
    out, widths = [], []
    for r in rows:
        x, y, w, h = r['bbox']
        img = cv2.imread(str(rec / 'frames' / f"{r['frame_idx']:06d}.jpg"))
        if img is not None:
            out.append(model.score(img, [x, y, x + w, y + h]))
            widths.append(w)
    return (st.median(out) if out else None), (st.median(widths) if widths else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parent.parent / 'robot_eval_20261209')
    p.add_argument('--all', action='store_true', help='also show attempts already in the log')
    a = p.parse_args()
    log = next(iter(sorted((a.dataset / 'logs').glob('sessions_*.jsonl'))), None)
    print('loading Hyp-OC ...', flush=True)
    model = ExtraPAD('hypoc_oulu_x255')
    seen = set()
    if log and not a.all:
        seen = {json.loads(l)['session_id'] for l in open(log, encoding='utf-8')}
    print(f'ready. threshold {T_REAL}, identity L2 < {L2_MAX}. waiting for attempts...\n', flush=True)
    while True:
        log = next(iter(sorted((a.dataset / 'logs').glob('sessions_*.jsonl'))), None)
        lines = open(log, encoding='utf-8').read().splitlines() if log else []
        for line in lines:
            try:
                s = json.loads(line)
            except ValueError:
                continue
            sid = s['session_id']
            if sid in seen:
                continue
            seen.add(sid)
            rec = a.dataset / 'records' / sid
            if not (rec / 'per_frame.jsonl').is_file():
                print(f"{s['start_utc'][11:19]} no recording", flush=True)
                continue
            try:
                pad, width = score(rec, model)
            except Exception as exc:
                print(f"{s['start_utc'][11:19]} scoring failed: {exc}", flush=True)
                continue
            labels = s.get('labels', {})
            l2 = s.get('identity_median_l2')
            mode = s['mode']
            ok_pad = pad is not None and pad >= T_REAL
            ok_id = l2 is not None and l2 < L2_MAX
            if mode == 'random':
                steps = s.get('c1_step_results') or []
                chal = all(x.get('outcome') == 'pass' for x in steps) if steps else None
            elif mode == 'voice_only':
                chal = s.get('c2_passed')
            else:
                chal = True
            if chal is None:
                verdict = 'NO CHALLENGE DATA'
            else:
                verdict = 'ACCEPT' if ok_pad and ok_id and chal else 'DENY'
            why = [] if verdict == 'ACCEPT' else (
                (['HypOC fake'] if not ok_pad else []) + (['identity'] if not ok_id else []) +
                (['challenge failed'] if chal is False else []))
            print(f"{s['start_utc'][11:19]} {mode:10s} {labels.get('attack_type', '?'):18s} "
                  f"HypOC={pad if pad is None else round(pad, 3)} L2={l2} challenge={chal} "
                  f"face={width and round(width)}px  ->  {verdict} {' '.join(why)}  (live: {s['final_decision']})",
                  flush=True)
        time.sleep(2)


if __name__ == '__main__':
    main()
