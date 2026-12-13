"""Offline model rerun; never imported by the live runner. See RAW_RESCORE.md.

Only this module's CLI loads models. Analysis and tests use plain dictionaries.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from collections import defaultdict

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
VERSION = 1
MODES = ('passive', 'random', 'voice_only')
WINDOWS = (1, 2, 3, 5)
PAD_GRID = tuple(i / 1000 for i in range(500, 1000))
L2_GRID = tuple(i / 4 for i in range(24, 49))
FRAME_FIELDS = ('session_id', 'frame_idx', 'perf_t', 'phase', 'face_count',
                'bbox', 'pad_v2', 'pad_v1se', 'pad_ensemble', 'embedding_norm',
                'claimed_identity', 'claimed_l2', 'best_identity', 'best_l2', 'error',
                'pad_model', 'pad_real')


def read_jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows, fields=None):
    iterator = iter(rows)
    first = next(iterator, None)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(first or {}))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(iterator)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def wilson(k, n):
    if not n:
        return None, None, None
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0., center - half), min(1., center + half)


def wait_for_idle():
    """Fail closed if tasklist or command-line inspection is unavailable.

    A 60-second poll only occurs when an identified competing job is running.
    No model imports occur before this check succeeds.
    """
    while True:
        task = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV'],
                              capture_output=True, text=True)
        if task.returncode or 'access denied' in (task.stdout + task.stderr).lower():
            raise RuntimeError('tasklist failed; cannot verify shared-machine idle state: '
                               + (task.stderr or task.stdout).strip())
        if 'python.exe' not in task.stdout.lower():
            return
        command = ("$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process "
                   "-Filter \"name = 'python.exe'\" | Select-Object ProcessId,CommandLine "
                   "| ConvertTo-Json -Compress")
        result = subprocess.run(['powershell', '-NoProfile', '-Command', command],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError('Cannot inspect Python command lines: ' + result.stderr.strip())
        procs = json.loads(result.stdout or '[]')
        if isinstance(procs, dict):
            procs = [procs]
        own_pids = (os.getpid(), os.getppid())  # Windows venv redirector may remain as parent.
        if any(not p.get('CommandLine') and p['ProcessId'] not in own_pids for p in procs):
            raise RuntimeError('A Python command line is unreadable; idle state unknown')
        busy = [p for p in procs if p['ProcessId'] not in own_pids and any(
            name in (p.get('CommandLine') or '').lower()
            for name in ('live_research_e2e_auth.py', 'inject_batch.py', 'raw_rescore.py',
                         'unittest discover'))]
        if not busy:
            return
        print('Waiting 60 seconds for competing Python PIDs: '
              + ', '.join(str(p['ProcessId']) for p in busy), flush=True)
        time.sleep(60)


def discover(dataset, session_paths=(), record_roots=()):
    paths = list(session_paths) or [dataset / 'logs/sessions_20261207_corrected.jsonl']
    paths += sorted(dataset.glob('inject_logs*/**/sessions*.jsonl'))
    sessions = {}
    for path in dict.fromkeys(paths):
        for row in read_jsonl(path):
            sid = row['session_id']
            old = sessions.get(sid)
            # Reset lifecycle rows are not additional trials; prefer terminal evidence.
            if old and old.get('final_decision') != 'INCOMPLETE' and row.get('final_decision') == 'INCOMPLETE':
                continue
            row['_source'] = str(path.resolve())
            sessions[sid] = row
    roots = [dataset / 'records', *record_roots]
    roots += [p.parent for p in dataset.glob('inject_logs*/**/records/*/meta.json')]
    records = {}
    for root in roots:
        if (root / 'meta.json').is_file():
            records[root.name] = root
        elif root.is_dir():
            records.update((p.name, p) for p in root.iterdir() if p.is_dir())
    for sid, s in sessions.items():
        if s.get('record_path'):
            p = Path(s['record_path'])
            if p.is_dir():
                records[sid] = p
    # This correction is idempotent; the corrected sessions remain authoritative.
    correction = dataset / 'label_corrections.txt'
    if correction.is_file() and 'd91db2a1' in correction.read_text(encoding='utf-8'):
        for sid, s in sessions.items():
            if sid.startswith('d91db2a1'):
                s['labels'] = dict(s.get('labels', {}), scenario_label='PRINT', attack_type='print')
    return sessions, records, paths


def claimed_identity(session, events, reenroll_utc, participant_ids=()):
    participant = session.get('labels', {}).get('participant', '').lower()
    if participant == 'seif' and session.get('start_utc', '') >= reenroll_utc:
        return 'seif6', 'seif_after_reenrollment'
    if participant and participant in participant_ids:
        # Opt-in: corrected participant label names a current gallery identity (12-09 ramy;
        # event expected_identity holds stale names friend/p2 from before the rename).
        return participant, 'participant_is_gallery_id'
    for event in events:
        if event['event'] in ('c1_result', 'window_close', 'c2_sentence_issued') and event.get('expected_identity'):
            return event['expected_identity'], 'event_expected_identity'
    return session.get('matched_id') or None, 'session_matched_id'


def window_scores(frames, start, end, seconds):
    """Half-open [start,start+W), never extend beyond recorded passive evidence."""
    if end is None or end + 1e-6 < start + seconds:
        return dict(pad=None, l2=None, n_frames=0, n_pad=0, n_identity=0,
                    status='not_evaluable', reason='short_or_unclosed_window')
    selected = [f for f in frames if start <= float(f['perf_t']) < start + seconds]
    pads = [float(f['pad_real'] if f.get('pad_model') else f['pad_v2']) for f in selected
            if finite(f.get('pad_real') if f.get('pad_model') else f.get('pad_v2'))]
    distances = [float(f['claimed_l2']) for f in selected if finite(f.get('claimed_l2'))]
    missing = any(any(reason in str(f.get('error', '')) for reason in
                      ('missing_jpeg', 'jpeg_decode_failed', 'missing_claimed_gallery')) for f in selected)
    return dict(pad=statistics.mean(pads) if pads else None,
                l2=statistics.median(distances) if distances else None,
                n_frames=len(selected), n_pad=len(pads), n_identity=len(distances),
                status='not_evaluable' if missing or not selected else 'ok',
                reason='missing_saved_frames' if missing or not selected else '')


def combine(mode, windows, t_pad, t_l2, c1=None, c2=None):
    if mode == 'voice_only' and c2 is None:
        return 'not_evaluable', 'c2_not_recorded'
    if mode == 'random' and c1 is None:
        return 'not_evaluable', 'c1_step_outcome_not_recorded'
    if mode == 'random' and c1 is False:
        return 'DENY', 'recorded_c1_step_failed'
    if mode == 'voice_only' and c2 is False:
        return 'DENY', 'recorded_c2_failed'
    if (not windows or (mode == 'random' and len(windows) != 2)
            or any(w['status'] != 'ok' for w in windows)):
        return 'not_evaluable', 'missing_passive_window_evidence'
    passed = all(finite(w['pad']) and finite(w['l2']) and
                 w['pad'] >= t_pad and w['l2'] < t_l2 for w in windows)
    return ('ACCEPT', 'raw_conjunction') if passed else ('DENY', 'raw_threshold_or_no_valid_score')


def attempt_evidence(session, events, frames, seconds, meta):
    """First pre/post interval per attempt, no restart/retry rescue or prefixes."""
    c1event = next((e for e in events if e['event'] == 'c1_result'), None)
    steps = ([e['result'] for e in events if e['event'] == 'c1_step_result']
             or (c1event or {}).get('step_results') or session.get('c1_step_results') or [])
    c1 = all(s.get('outcome') == 'pass' for s in steps) if steps else None
    c2event = next((e for e in events if e['event'] == 'c2_result'), None)
    c2 = bool(c2event['passed']) if c2event else None
    mode = session['mode']
    closes = [e for e in events if e['event'] == 'window_close']
    opens = [e for e in events if e['event'] == 'window_open']
    windows = []
    for post in ([False, True] if mode == 'random' and c1 else [False]):
        phase_closes = [e for e in closes if bool(e.get('post_challenge1')) == post]
        boundary = float(c1event['perf_t']) if c1event else math.inf
        phase_opens = [e for e in opens if (float(e['perf_t']) > boundary) == post]
        opening = phase_opens[0] if phase_opens else None
        closing = phase_closes[0] if phase_closes else None
        w = window_scores(frames, float(opening['perf_t']),
                          float(closing['perf_t']) if closing else None, seconds) if opening else dict(
                              pad=None, l2=None, status='not_evaluable', reason='no_open',
                              n_frames=0, n_pad=0, n_identity=0)
        w.update(stage='post_c1' if post else 'pre', start=opening['perf_t'] if opening else None,
                 close=closing['perf_t'] if closing else None)
        if not meta.get('complete') or meta.get('recording_failed') or meta.get('dropped_metadata_count'):
            w.update(status='not_evaluable', reason='incomplete_recording')
        windows.append(w)
    return windows, c1, c2


def operating_point(candidates, target):
    """No attack data. Closest FRR <= target; ties stricter PAD, then smaller L2."""
    eligible = [c for c in candidates if c['n'] and c['not_evaluable'] == 0 and c['rejected'] / c['n'] <= target + 1e-12]
    return max(eligible, key=lambda c: (c['rejected'] / c['n'], c['t_pad'], -c['t_l2'])) if eligible else None


class RawModels:
    """Local ONNX weights only, one CPU thread per model; no downloads or TF."""
    def __init__(self, gallery_path):
        import numpy as np
        import onnxruntime as ort
        import cv2
        cv2.setNumThreads(1)
        # Import the native crop as a standalone file, avoiding DeepFace/TF startup.
        utils = BASE / '.venv_auth/Lib/site-packages/deepface/models/spoofing/FasNetUtils.py'
        spec = importlib.util.spec_from_file_location('raw_native_crop', utils)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.crop = module.crop
        self.np = np
        self.cv2 = cv2
        from research_facenet_scrfd_align import FACENET_5PT_TMPL_160
        self.template = FACENET_5PT_TMPL_160
        self.paths = {
            'scrfd': ROOT / 'face_detection/models/buffalo_m/buffalo_m/det_2.5g.onnx',
            'v2': Path.home() / '.deepface/weights/2.7_80x80_MiniFASNetV2.onnx',
            'v1se': Path.home() / '.deepface/weights/4_0_0_80x80_MiniFASNetV1SE.onnx',
            'facenet': BASE / 'data/facenet_onnx/facenet128_deepface_vigil.onnx'}
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sessions = {k: ort.InferenceSession(str(p), sess_options=so,
                                               providers=['CPUExecutionProvider']) for k, p in self.paths.items()}
        from insightface.model_zoo.scrfd import SCRFD
        self.detector = SCRFD(str(self.paths['scrfd']), session=self.sessions['scrfd'])
        self.detector.prepare(-1, det_thresh=.5)
        self.gallery = {k: np.asarray(v['embeddings'], dtype=np.float64)
                        for k, v in json.loads(gallery_path.read_text(encoding='utf-8'))['identities'].items()
                        if v.get('embeddings')}
        for k, matrix in self.gallery.items():
            if matrix.ndim != 2 or matrix.shape[1] != 128 or not np.isfinite(matrix).all():
                raise ValueError('Malformed frontal gallery: ' + k)

    def forward(self, name, batch):
        s = self.sessions[name]
        return self.np.asarray(s.run(None, {s.get_inputs()[0].name:
                               self.np.ascontiguousarray(batch, dtype=self.np.float32)})[0]).reshape(-1)

    def score(self, path, claim):
        np, cv2 = self.np, self.cv2
        row = dict.fromkeys(FRAME_FIELDS, '')
        row['claimed_identity'] = claim or ''
        image = cv2.imread(str(path))
        if image is None:
            row['error'] = 'missing_jpeg' if not path.is_file() else 'jpeg_decode_failed'
            return row
        boxes, landmarks = self.detector.detect(image, input_size=(640, 640), det_thresh=.5)
        row['face_count'] = len(boxes) if boxes is not None else 0
        if not row['face_count']:
            row['error'] = 'no_face'
            return row
        index = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        box = boxes[index, :4]
        row['bbox'] = json.dumps(box.tolist())
        from fasnet_liveness import bbox_xyxy_to_xywh
        xywh = bbox_xyxy_to_xywh(box)
        errors = []
        if claim not in self.gallery:
            errors.append('missing_claimed_gallery')
        for name, scale in (('v2', 2.7), ('v1se', 4.)):
            try:
                crop = self.crop(image, xywh, scale, 80, 80)
                scores = self.forward(name, crop[None, ...])
                if len(scores) != 3 or not np.isfinite(scores).all() or abs(float(scores.sum()) - 1) > .001:
                    raise ValueError('Expected exported softmax probabilities')
                row['pad_' + name] = float(scores[1])
            except Exception as exc:
                errors.append(name + ':' + str(exc))
        if finite(row['pad_v2']) and finite(row['pad_v1se']):
            row['pad_ensemble'] = (row['pad_v2'] + row['pad_v1se']) / 2
        try:
            pts = np.asarray(landmarks[index], dtype=np.float32)
            if pts.shape != (5, 2) or not np.isfinite(pts).all():
                raise ValueError('invalid_landmarks')
            # Same affine template/BGR/NHWC /255 contract; no pose or eye-distance gate.
            matrix, _ = cv2.estimateAffinePartial2D(pts, self.template, method=cv2.LMEDS)
            if matrix is None or not np.isfinite(matrix).all():
                raise ValueError('affine_failed')
            aligned = cv2.warpAffine(image, matrix, (160, 160), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            batch = aligned.astype(np.float32)
            if batch.max() > 1.:
                batch /= 255.
            embedding = self.forward('facenet', batch[None, ...])
            if embedding.shape != (128,) or not np.isfinite(embedding).all():
                raise ValueError('invalid_embedding')
            row['embedding_norm'] = float(np.linalg.norm(embedding))
            distances = {k: float(np.linalg.norm(v - embedding, axis=1).min()) for k, v in self.gallery.items()}
            row['claimed_l2'] = distances.get(claim, '')
            if distances:
                row['best_identity'] = min(distances, key=distances.get)
                row['best_l2'] = distances[row['best_identity']]
        except Exception as exc:
            errors.append('facenet:' + str(exc))
        row['error'] = ';'.join(errors)
        return row


def record_token(record, claim, provenance):
    timeline = record / 'frames.csv'
    images = sorted((record / 'frames').glob('*.jpg'))
    fingerprint = dict(version=VERSION, claim=claim, models=provenance,
                       metadata={p.name: digest(p) for p in (timeline, record / 'meta.json') if p.is_file()},
                       images=[(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in images])
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()


WINDOW_PHASES = ('COLLECTING_PAD', 'COLLECTING_POST_C1_PAD', 'REBUILT_UNKNOWN')


def window_rows(rows, provenance):
    """Opt-in (--window-phases-only): passive windows only ever contain these phases, so
    challenge/post-decision frames cannot change any decision; skip them to save time."""
    if provenance.get('frames') != 'window_phases':
        return rows
    return [r for r in rows if r.get('phase', '') in WINDOW_PHASES]


def score_record(record, session, claim, cache, models, provenance):
    timeline = record / 'frames.csv'
    if not timeline.is_file():
        return []
    token = record_token(record, claim, provenance)
    target = cache / (session['session_id'] + '.csv')
    stamp = target.with_suffix('.json')
    if target.is_file() and stamp.is_file() and json.loads(stamp.read_text())['fingerprint'] == token:
        with target.open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    with timeline.open(encoding='utf-8', newline='') as f:
        rows = window_rows(list(csv.DictReader(f)), provenance)
    scored = []
    for row in rows:
        result = models.score(record / 'frames' / f"{int(row['frame_idx']):06d}.jpg", claim)
        result.update(session_id=session['session_id'], frame_idx=row['frame_idx'],
                      perf_t=row['perf_t'], phase=row.get('phase', ''))
        scored.append(result)
    temp = target.with_suffix('.tmp')
    write_csv(temp, scored, FRAME_FIELDS)
    temp.replace(target)
    stamp.write_text(json.dumps(dict(fingerprint=token, n_frames=len(scored))), encoding='utf-8')
    return scored


def rescore_cached_pad(record, session, claim, source_cache, cache, model, provenance,
                       source_provenance):
    """Read-only reuse; reject missing/stale cache instead of rerunning identity."""
    sid = session['session_id']
    source = source_cache / (sid + '.csv')
    stamp = source.with_suffix('.json')
    if not source.is_file() or not stamp.is_file():
        raise ValueError('Missing frozen SCRFD/FaceNet cache: ' + sid)
    if json.loads(stamp.read_text())['fingerprint'] != record_token(record, claim, source_provenance):
        raise ValueError('Stale frozen cache (claim/record/model provenance): ' + sid)
    token = record_token(record, claim, dict(provenance, source_csv=digest(source)))
    target = cache / (sid + '.csv')
    target_stamp = target.with_suffix('.json')
    if target.is_file() and target_stamp.is_file() and json.loads(target_stamp.read_text())['fingerprint'] == token:
        with target.open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    with source.open(encoding='utf-8', newline='') as f:
        rows = window_rows(list(csv.DictReader(f)), provenance)
    import cv2
    for row in rows:
        if row['claimed_identity'] != (claim or ''):
            raise ValueError('Cached claim mismatch: ' + sid)
        row.update(pad_model=model.name, pad_real='')
        if not row.get('bbox'):
            continue  # observed no-face remains a rejection; no detector rerun
        image_path = record / 'frames' / f"{int(row['frame_idx']):06d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError('Missing/invalid saved JPEG: ' + str(image_path))
        # Inference/adapter failures abort; they must not masquerade as natural PAD errors.
        row['pad_real'] = model.score(image, json.loads(row['bbox']))
    temp = target.with_suffix('.tmp')
    write_csv(temp, rows, FRAME_FIELDS)
    temp.replace(target)
    target_stamp.write_text(json.dumps(dict(fingerprint=token, n_frames=len(rows))), encoding='utf-8')
    return rows


def group_key(session):
    labels = session.get('labels', {})
    attack = labels.get('attack_type') or 'none'
    injection = attack.startswith('inject') or str(session.get('input_source', '')).startswith('file:')
    return (session['mode'], attack, labels.get('condition') or 'unspecified',
            'injection' if injection else 'robot',
            'dryrun' if labels.get('participant', '').lower() == 'dryrun' else 'main')


def metrics(decisions, genuine, attack_type='', source='robot'):
    accepted = decisions.count('ACCEPT')
    rejected = decisions.count('DENY')
    n = accepted + rejected
    k = rejected if genuine else accepted
    rate, low, high = wilson(k, n)
    metric = ('FRR_BPCER' if genuine else 'injection_acceptance' if source == 'injection'
              else 'impostor_FAR' if attack_type == 'unenrolled' else 'APCER')
    return dict(metric=metric, errors=k, n=n,
                not_evaluable=len(decisions) - n, rate=rate, ci_low=low, ci_high=high)


def live_summary(sessions):
    groups = defaultdict(list)
    for session in sessions.values():
        if session['mode'] in MODES:
            groups[group_key(session)].append(session)
    return [dict(mode=key[0], attack_type=key[1], condition=key[2], source=key[3], cohort=key[4],
                 **metrics([s['final_decision'] for s in rows], key[1] == 'none', key[1], key[3]))
            for key, rows in groups.items()]


def analyze(sessions, evidence, out, fixed_l2=9.):
    """Stream the full sweep to disk; memory is O(attempts + threshold grid)."""
    selected = {sid: s for sid, s in sessions.items() if s['mode'] in MODES}
    groups = defaultdict(list)
    for sid, s in selected.items():
        groups[group_key(s)].append(sid)
    candidates = defaultdict(list)
    summary_fields = ['W', 't_pad', 't_l2', 'mode', 'attack_type', 'condition', 'source',
                      'cohort', 'metric', 'errors', 'n', 'not_evaluable', 'rate', 'ci_low', 'ci_high']
    det = []
    decision_fields = ['session_id', 'mode', 'W', 't_pad', 't_l2', 'decision', 'reason']
    with gzip.open(out / 'decisions.csv.gz', 'wt', encoding='utf-8', newline='') as df, \
            gzip.open(out / 'summary.csv.gz', 'wt', encoding='utf-8', newline='') as sf:
        dw = csv.DictWriter(df, fieldnames=decision_fields)
        sw = csv.DictWriter(sf, fieldnames=summary_fields)
        dw.writeheader()
        sw.writeheader()
        for seconds in WINDOWS:
            for pad in PAD_GRID:
                for l2 in L2_GRID:
                    results = {}
                    for sid, s in selected.items():
                        ev = evidence.get((sid, seconds))
                        decision, reason = combine(s['mode'], *ev[:1], pad, l2, *ev[1:]) if ev else (
                            'not_evaluable', 'no_record')
                        results[sid] = decision
                        dw.writerow(dict(session_id=sid, mode=s['mode'], W=seconds, t_pad=pad,
                                         t_l2=l2, decision=decision, reason=reason))
                    for key, ids in groups.items():
                        mode, attack, condition, source, cohort = key
                        m = metrics([results[sid] for sid in ids], attack == 'none', attack, source)
                        sw.writerow(dict(W=seconds, t_pad=pad, t_l2=l2, mode=mode, attack_type=attack,
                                         condition=condition, source=source, cohort=cohort, **m))
                    for mode in MODES:
                        base = [results[sid] for sid, s in selected.items() if s['mode'] == mode
                                and s.get('labels', {}).get('participant') == 'seif'
                                and s['labels'].get('attack_type') == 'none'
                                and s['labels'].get('condition') == 'baseline']
                        m = metrics(base, True)
                        candidates[(mode, seconds)].append(dict(t_pad=pad, t_l2=l2, rejected=m['errors'],
                                                               n=m['n'], not_evaluable=m['not_evaluable']))
                        if l2 == fixed_l2:
                            attacks = [results[sid] for sid, s in selected.items() if s['mode'] == mode
                                       and group_key(s)[1] != 'none' and group_key(s)[3:] == ('robot', 'main')]
                            a = metrics(attacks, False)
                            det.append(dict(mode=mode, W=seconds, t_pad=pad, t_l2=l2,
                                            frr=m['rate'], genuine_n=m['n'], genuine_not_evaluable=m['not_evaluable'],
                                            attack_acceptance=a['rate'], attack_n=a['n'],
                                            attack_not_evaluable=a['not_evaluable']))
    write_csv(out / 'det.csv', det)
    op_rows = []
    choices = []
    for (mode, seconds), options in candidates.items():
        for target in (.1, .2):
            op = operating_point(options, target)
            choices.append(dict(mode=mode, W=seconds, target_frr=target, status='selected' if op else 'infeasible',
                                t_pad=op['t_pad'] if op else None, t_l2=op['t_l2'] if op else None))
            for key, ids in groups.items():
                if key[0] != mode:
                    continue
                # Baseline genuine rows are Seif only, matching threshold selection.
                if key[1] == 'none':
                    ids = [sid for sid in ids if selected[sid]['labels'].get('participant') == 'seif'
                           or key[-1] == 'dryrun']
                if not ids:
                    continue
                raw = []
                if op:
                    for sid in ids:
                        ev = evidence.get((sid, seconds))
                        raw.append(combine(mode, ev[0], op['t_pad'], op['t_l2'], ev[1], ev[2])[0]
                                   if ev else 'not_evaluable')
                else:
                    raw = ['not_evaluable'] * len(ids)
                live = [selected[sid].get('final_decision') for sid in ids]
                paired_live = [d for d, r in zip(live, raw) if r in ('ACCEPT', 'DENY')]
                for system, decisions in [('raw', raw), ('live_all', live), ('live_raw_evaluable', paired_live)]:
                    op_rows.append(dict(mode=mode, W=seconds, target_frr=target,
                                        op_status='selected' if op else 'infeasible',
                                        t_pad=op['t_pad'] if op else None, t_l2=op['t_l2'] if op else None,
                                        attack_type=key[1], condition=key[2], source=key[3], cohort=key[4],
                                        system=system, **metrics(decisions, key[1] == 'none', key[1], key[3])))
    write_csv(out / 'operating_points.csv', choices)
    write_csv(out / 'operating_point_metrics.csv', op_rows)
    write_csv(out / 'live_summary.csv', live_summary(selected))
    plot_det(det, out)


def plot_det(rows, out):
    """Standalone PNGs using OpenCV, available in the inference environment."""
    import cv2
    import numpy as np
    for mode in MODES:
        canvas = np.full((650, 900, 3), 255, dtype=np.uint8)
        def label(s, x, y, color=(0, 0, 0), scale=.55):
            cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        label(f'{mode}: threshold sweep, L2 < {rows[0]["t_l2"]:g}', 80, 35)
        for i in range(6):
            x, y = 100 + i * 140, 550 - i * 90
            cv2.line(canvas, (x, 100), (x, 550), (225, 225, 225))
            cv2.line(canvas, (100, y), (800, y), (225, 225, 225))
            label(str(i * 20), x - 10, 575)
            label(str(i * 20), 55, y + 5)
        label('Genuine rejection (%)', 330, 615)
        label('Attack acceptance (%)', 100, 80)
        colors = [(200, 80, 0), (0, 140, 0), (0, 0, 210), (160, 0, 160)]
        any_points = False
        for seconds, color in zip(WINDOWS, colors):
            points = [(int(100 + 700 * r['frr']), int(550 - 450 * r['attack_acceptance']))
                      for r in rows if r['mode'] == mode and r['W'] == seconds
                      and r['frr'] is not None and r['attack_acceptance'] is not None]
            if points:
                cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2)
                any_points = True
            label(f'W={seconds}s', 160 + WINDOWS.index(seconds) * 160, 65, color)
        if not any_points:
            label('No evaluable recorded attack trials for this mode', 180, 320)
        label('Empirical linear-axis DET-style curve; pooled physical attacks only.', 100, 640, scale=.45)
        cv2.imwrite(str(out / f'det_{mode}.png'), canvas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'robot_eval_20261207')
    parser.add_argument('--sessions', type=Path, nargs='*', default=[])
    parser.add_argument('--records', type=Path, nargs='*', default=[])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--pad-model', choices=('minifasnet_v2', 'anti_spoof_mn3', 'deeppixbis_oulu', 'hypoc_oulu', 'hypoc_oulu_x255', 'hypoc_replay_x255', 'hypoc_casia_x255', 'clip_zeroshot'),
                        default='minifasnet_v2')
    parser.add_argument('--gallery', type=Path, default=BASE / 'data/identity_calibration/enrollments_live.json')
    parser.add_argument('--reenroll-utc', default='2026-12-07T11:20:05.849410+00:00',
                        help='First corrected session using Seif6, inclusive; override for other datasets')
    parser.add_argument('--fixed-l2', type=float, choices=L2_GRID, default=9.)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--window-phases-only', action='store_true',
                        help='Score only passive-window phases (challenge frames never enter a decision)')
    parser.add_argument('--claim-participant-ids', nargs='*', default=[],
                        help='Participants whose corrected label is used as the claimed gallery id (opt-in)')
    args = parser.parse_args(argv)
    started = time.perf_counter()
    extra = args.pad_model != 'minifasnet_v2'
    out = args.out or args.dataset / ('raw_rescore_' + args.pad_model if extra else 'raw_rescore')
    source_cache = args.dataset / 'raw_rescore/cache'
    if extra and out.resolve() == source_cache.parent.resolve():
        raise ValueError('Extra PAD output must not overwrite the frozen baseline')
    if args.gallery.resolve().is_relative_to(out.resolve()):
        raise ValueError('Output cannot contain the gallery')
    protected = BASE / 'data/identity_calibration'
    if out.resolve().is_relative_to(protected.resolve()):
        raise ValueError('Output must not be in identity_calibration')
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'cache'
    cache.mkdir(exist_ok=True)
    sessions, records, paths = discover(args.dataset, args.sessions, args.records)
    inventory = []
    for sid, s in sessions.items():
        record = records.get(sid)
        events = read_jsonl(record / 'events.jsonl') if record else []
        claim, rule = claimed_identity(s, events, args.reenroll_utc, set(args.claim_participant_ids))
        ready = bool(record and all((record / name).is_file() for name in
                                    ('frames.csv', 'meta.json', 'events.jsonl', 'per_frame.jsonl')))
        inventory.append(dict(session_id=sid, mode=s['mode'], source=s['_source'],
                              record=str(record or ''), record_ready=ready,
                              claimed_identity=claim, identity_rule=rule, **s.get('labels', {})))
    write_csv(out / 'coverage.csv', inventory)
    write_csv(out / 'live_summary.csv', live_summary(sessions))
    manifest = dict(version=VERSION, command=__import__('sys').argv, reenroll_utc=args.reenroll_utc,
                    pad_model=args.pad_model, score_field='pad_real' if extra else 'pad_v2',
                    session_files={str(p): digest(p) for p in paths if p.is_file()},
                    gallery=str(args.gallery.resolve()), gallery_sha256=digest(args.gallery),
                    thresholds=dict(W=WINDOWS, pad=PAD_GRID, l2=L2_GRID),
                    op_rule='per mode and W; all Seif baseline attempts evaluable; highest FRR <= target; ties higher PAD then lower L2; attacks unused',
                    primary_W=5, n_sessions=len(sessions), n_records_ready=sum(r['record_ready'] for r in inventory))
    if args.audit_only:
        manifest['status'] = 'audit_only_no_models_or_sweep_run'
        (out / 'audit.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(json.dumps({k: manifest[k] for k in ('status', 'n_sessions', 'n_records_ready')}))
        return
    manifest_path = out / 'manifest.json'
    manifest['status'] = 'checking_shared_machine_idle'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    try:
        if not os.environ.get('VIGIL_RESCORE_PARALLEL_OK'):
            wait_for_idle()
    except Exception as exc:
        manifest.update(status='blocked_idle_check', error=str(exc), runtime_s=time.perf_counter() - started)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        raise
    lock = out / '.heavy.lock'
    # Exclusive creation prevents two scorer invocations sharing a cache.
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    try:
        source_provenance = None
        if extra:
            original = json.loads((source_cache.parent / 'manifest.json').read_text(encoding='utf-8'))
            if original.get('status') != 'complete' or original['gallery_sha256'] != manifest['gallery_sha256'] or original['reenroll_utc'] != args.reenroll_utc:
                raise ValueError('Frozen baseline incomplete or gallery/claim protocol changed')
            source_provenance = original['model_sha256']
            from pad_extra_models import ExtraPAD
            models = ExtraPAD(args.pad_model)
        else:
            models = RawModels(args.gallery)
        model_hashes = {k: digest(p) for k, p in models.paths.items()}
        model_hashes['gallery'] = manifest['gallery_sha256']
        model_hashes['scorer'] = digest(Path(__file__))
        if args.window_phases_only:
            model_hashes['frames'] = 'window_phases'
        if extra:
            model_hashes['adapter'] = digest(BASE / 'pad_extra_models.py')
            manifest['source_cache'] = str(source_cache.resolve())
            manifest['source_manifest_sha256'] = digest(source_cache.parent / 'manifest.json')
            manifest['crop_protocol'] = ('OMZ demo square 1.2x clipped' if args.pad_model == 'anti_spoof_mn3'
                                         else 'SCRFD box no margin, upstream Hyp-OC transform' if args.pad_model == 'hypoc_oulu'
                                         else 'SCRFD box no margin, Hyp-OC transform with 0-255 input (NON-upstream)' if args.pad_model.endswith('_x255')
                                         else 'SCRFD 1.5x square, open_clip preprocess' if args.pad_model == 'clip_zeroshot'
                                         else 'Bob FaceCropBoundingBox resize=True; not default eye-aligned OULU crop')
        manifest['model_sha256'] = model_hashes
        evidence, all_windows, live_windows = {}, [], []
        with (out / 'frames_raw.csv').open('w', encoding='utf-8', newline='') as combined:
            writer = csv.DictWriter(combined, fieldnames=FRAME_FIELDS)
            writer.writeheader()
            for i, row in enumerate(inventory):
                if not row['record_ready']:
                    continue
                sid = row['session_id']
                s, record = sessions[sid], Path(row['record'])
                frames = (rescore_cached_pad(record, s, row['claimed_identity'], source_cache, cache,
                                             models, model_hashes, source_provenance) if extra else
                          score_record(record, s, row['claimed_identity'], cache, models, model_hashes))
                writer.writerows(frames)
                events = read_jsonl(record / 'events.jsonl')
                meta = json.loads((record / 'meta.json').read_text(encoding='utf-8'))
                for seconds in WINDOWS:
                    ev = attempt_evidence(s, events, frames, seconds, meta)
                    evidence[sid, seconds] = ev
                    all_windows.extend(dict(session_id=sid, mode=s['mode'], W=seconds, **w) for w in ev[0])
                    for close in (e for e in events if e['event'] == 'window_close'):
                        opening = next((e for e in events if e['event'] == 'window_open'
                                        and e.get('window_id') == close.get('window_id')), None)
                        if opening:
                            w = window_scores(frames, float(opening['perf_t']), float(close['perf_t']), seconds)
                            live_windows.append(dict(session_id=sid, mode=s['mode'], W=seconds,
                                window_id=close.get('window_id'), post_challenge1=bool(close.get('post_challenge1')),
                                start=opening['perf_t'], close=close['perf_t'], **w))
                print(f'{i + 1}/{len(inventory)} {sid}: {len(frames)} frames; {time.perf_counter() - started:.1f}s', flush=True)
        write_csv(out / 'windows_raw.csv', all_windows)
        write_csv(out / 'live_windows_raw.csv', live_windows)
        del models
        analyze(sessions, evidence, out, args.fixed_l2)
        manifest.update(status='complete', runtime_s=time.perf_counter() - started)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'Complete in {manifest["runtime_s"]:.1f}s: {out}', flush=True)
    except BaseException as exc:
        manifest.update(status='failed_or_interrupted', error=f'{type(exc).__name__}: {exc}',
                        runtime_s=time.perf_counter() - started)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
