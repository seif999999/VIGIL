"""Best-effort research observer. No models, auth decisions or synchronous IO.

JPEGs and brightness statistics are produced only by the worker. Metadata has
its own bounded queue so image overload does not normally lose PAD evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import queue
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2

from research_e2e_perf import LatestFrameReader

POST_DECISION_PHASES = frozenset({'ACCEPT', 'DENY', 'CHALLENGE2_BLOCKED'})
POST_DECISION_TAIL_FRAMES = 15


def utc():
    return datetime.now(timezone.utc).isoformat()


def observer_call(observer, method, *args, **kwargs):
    """An observer failure must never escape into authentication."""
    if observer is None:
        return None
    try:
        return getattr(observer, method)(*args, **kwargs)
    except Exception as exc:
        print(f"[WARN] recording {method} failed: {exc}", file=sys.stderr)
        return None


class AttemptRecorder:
    def __init__(self, root, attempt, *, labels, thresholds, camera_source,
                 image_queue_size=32, metadata_queue_size=256):
        self.root = Path(root).resolve()
        gallery = (Path(__file__).parent / 'data').resolve()
        if self.root == gallery or gallery in self.root.parents:
            raise ValueError('record-dir must be outside liveness/data')
        self.attempt = attempt
        self.base_meta = dict(
            pad_backend=getattr(attempt, "pad_backend", "fasnet"),
            pad_hypoc_threshold=getattr(attempt, "pad_hypoc_threshold", None),
            identity_backend=str(
                getattr(attempt, "identity_backend", None) or "arcface"
            ),
            labels=asdict(labels),
            thresholds=thresholds,
            camera_source=str(camera_source),
            input_source=str(camera_source),
            schema_version=1,
        )
        self.images = queue.Queue(maxsize=image_queue_size)
        self.metadata = queue.Queue(maxsize=metadata_queue_size)
        self.stop = threading.Event()
        self.disabled = False
        self.local = threading.local()
        self.lock = threading.Lock()
        self.states = {}
        self.current = None
        self.context = dict(c1_instruction=None, c1_step=None, c2_sentence_id=None)
        self.current_window = None
        self.worker = threading.Thread(target=self._work, name='research-recording', daemon=True)
        self.worker.start()

    def _state(self):
        sid = self.attempt.session_id
        with self.lock:
            if sid not in self.states:
                self.states[sid] = dict(session_id=sid, attempt_id=self.attempt.attempt_id,
                    mode=self.attempt.auth_mode, hypoc_scores={}, pad_hypoc_median=None,
                    frames_received=0, frames_written=0,
                    dropped_frame_count=0, dropped_metadata_count=0, first_perf=None,
                    last_perf=None, finished=False, labels=dict(self.base_meta['labels']))
            self.current = self.states[sid]
            if getattr(self.attempt, 'audio_input_source', None):
                self.current['audio_input_source'] = dict(self.attempt.audio_input_source)
            self.attempt.record_path = str(self.root / sid)
            return self.current

    def _put(self, kind, payload, state=None):
        if self.disabled:
            return
        state = state or self._state()
        try:
            self.metadata.put_nowait((state, kind, payload))
        except queue.Full:
            state['dropped_metadata_count'] += 1

    def event(self, name, **values):
        row = dict(event=name, utc=utc(), perf_t=time.perf_counter(),
                   pad_backend=self.base_meta["pad_backend"],
                   pad_hypoc_threshold=self.base_meta["pad_hypoc_threshold"],
                   pad_hypoc_median=getattr(self.attempt, "pad_median", None)
                   if self.base_meta["pad_backend"] == "hypoc" else None)
        row.update(values)
        if name == 'window_close':
            self._state()['pad_hypoc_median'] = row.get('pad_hypoc_median')
        self._put('event', row)

    def update_labels(self, labels):
        """Refresh the open attempt; preserve labels of already finished attempts."""
        state = self._state()
        values = asdict(labels)
        with self.lock:
            self.base_meta['labels'] = dict(values)
            if not state['finished']:
                merged = dict(values)
                probe_meta = state.get('neck_probe')
                if probe_meta:
                    merged['neck_probe'] = dict(probe_meta)
                state['labels'] = merged

    def window(self, t0, *, continuity_prefix=(), identity_prefix=()):
        if t0 != self.current_window:
            self.current_window = t0
            self.event('window_open', window_id=t0, perf_t=t0,
                       continuity_prefix=list(continuity_prefix), identity_prefix=list(identity_prefix))

    def prompt(self, i, n, direction, sequence):
        self.context.update(c1_instruction=str(getattr(direction, 'value', direction)), c1_step=i)
        self.event('challenge_issued', direction=self.context['c1_instruction'], step=i, n_steps=n)

    def frame(self, frame):
        if self.disabled:
            return
        state = self._state()
        # 11-27 disk: after the final decision the runner idles until R; keep
        # only a short tail (rehearsal: 97% of one attempt's JPEGs were idle).
        if str(getattr(self.attempt.phase, 'value', self.attempt.phase)) in POST_DECISION_PHASES:
            with self.lock:
                state['post_decision_frames'] = state.get('post_decision_frames', 0) + 1
                if state['post_decision_frames'] > POST_DECISION_TAIL_FRAMES:
                    return
        now = time.perf_counter()
        with self.lock:
            idx = state['frames_received']
            state['frames_received'] += 1
            state['first_perf'] = now if state['first_perf'] is None else state['first_perf']
            state['last_perf'] = now
        # Keep a raw snapshot because C1 draws its HUD directly onto the frame.
        snapshot = frame.copy()
        from neck_probe import phase_label_for_recording

        phase = phase_label_for_recording(self.attempt)
        context = dict(self.context)
        if phase != 'CHALLENGE1_RUNNING':
            context.update(c1_instruction=None, c1_step=None)
        if phase != 'CHALLENGE2_RUNNING':
            context['c2_sentence_id'] = None
        row = dict(frame_idx=idx, perf_t=now, utc=utc(), phase=phase, **context)
        self.local.last = (state, row, snapshot)
        try:
            self.images.put_nowait((state, row, snapshot))
        except queue.Full:
            state['dropped_frame_count'] += 1
            # Keep the timeline even when the JPEG is dropped.
            self._put('frame_dropped', row, state)

    def hypoc_score(self, row, binding):
        if binding is None:
            return
        state, frame_row, _ = binding
        fields = {k: v for k, v in row.items() if k.startswith('pad_hypoc')}
        with self.lock:
            state['hypoc_scores'][str(frame_row['frame_idx'])] = fields
        self._put('event', dict(event='hypoc_score', frame_idx=frame_row['frame_idx'],
                  perf_t=row['perf_t'], pad_backend='hypoc', **fields), state)

    def evaluation(self, row, *, bbox=None, yaw=None, pitch=None, **values):
        last = getattr(self.local, 'last', None)
        if last is None:
            return
        state, frame_row, snapshot = last
        data = dict(frame_row, pad_backend=self.base_meta["pad_backend"], pad_hypoc=None,
                    pad_hypoc_threshold=self.base_meta["pad_hypoc_threshold"],
                    pad_hypoc_median=None)
        data.update(row)
        data.update(bbox=bbox, face_detected=row.get('face_decision') == 'FACE_OK',
                    face_width_px=(bbox[2] if bbox else None), yaw=yaw, pitch=pitch,
                    in_pad_window=False)
        data.update(values)
        self._put('eval', (data, snapshot), state)

    def detection(self, det, *, yaw=None, pitch=None, **values):
        faces = getattr(det, 'faces', ()) or ()
        f = faces[0] if len(faces) == 1 else None
        bbox = [float(f.x1), float(f.y1), float(f.x2-f.x1), float(f.y2-f.y1)] if f else None
        row = dict(face_decision=str(getattr(det.decision, 'value', det.decision)),
                   fasnet_native_class=None, fasnet_real_score_avg=None,
                   fasnet_spoof_score_combined=None, fasnet_error=None)
        self.evaluation(row, bbox=bbox, yaw=yaw, pitch=pitch,
                        facenet_l2=None, matched_id=None, gallery_distances=None, **values)

    def binding(self):
        return getattr(self.local, 'last', None)

    def models(self, details, binding=None, perf_t=None, *, yaw=None, pitch=None):
        if not details:
            return
        previous = getattr(self.local, 'last', None)
        if binding is not None:
            self.local.last = binding
        try:
            det, fas, match = (details.get(k) for k in ('detection', 'fasnet', 'identity'))
            faces = getattr(det, 'faces', ()) or ()
            f = faces[0] if len(faces) == 1 else None
            bbox = [float(f.x1), float(f.y1), float(f.x2-f.x1), float(f.y2-f.y1)] if f else None
            self.evaluation(dict(
                face_decision=str(getattr(getattr(det, 'decision', None), 'value', 'ERROR')),
                fasnet_native_class=getattr(getattr(fas, 'predicted_class', None), 'value', None),
                fasnet_real_score_avg=getattr(fas, 'real_score_avg', None),
                fasnet_spoof_score_combined=getattr(fas, 'spoof_score_combined', None),
                fasnet_error=getattr(fas, 'error', None)), bbox=bbox, yaw=yaw, pitch=pitch,
                facenet_l2=getattr(match, 'best_distance', None),
                matched_id=getattr(match, 'best_identity_candidate', None),
                gallery_distances=getattr(match, 'distances', None),
                evaluated_perf_t=perf_t)
        finally:
            self.local.last = previous

    def audio(self, capture):
        self._put('audio', capture.audio.copy())
        self.event('c2_response_start', utc=capture.response_start_utc,
                   perf_t=getattr(capture, 'response_start_t', None))
        self.event('c2_response_end', utc=capture.response_end_utc,
                   perf_t=getattr(capture, 'response_end_t', None))

    def finish(self, decision, reason):
        state = self._state()
        if state['finished']:
            return
        self.event('final_decision', decision=str(decision), reason=str(reason))
        state['finished'] = True

    def reset(self):
        self.current_window = None
        self.context.update(c1_instruction=None, c1_step=None, c2_sentence_id=None)
        self._state()

    def close(self, timeout=2.0):
        self.stop.set()
        self.worker.join(timeout=timeout)
        if self.worker.is_alive():
            print('[WARN] recording worker still draining; record may be incomplete', file=sys.stderr)

    def _work(self):
        contexts = {}
        try:
            try:
                version = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
                    capture_output=True, text=True, timeout=2,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.strip() or None
            except Exception:
                version = None
            versions = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                        for name in ('live_research_e2e_auth.py', 'research_e2e_decision.py',
                                     'research_e2e_pad.py', 'c2_voice.py', 'c2_voice_runtime.py',
                                     'research_recording.py')}
            while not self.stop.is_set() or not self.metadata.empty() or not self.images.empty():
                worked = False
                for q in (self.metadata, self.images):
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        continue
                    worked = True
                    state = item[0]
                    sid = state['session_id']
                    if sid not in contexts:
                        path = self.root / sid
                        path.mkdir(parents=True, exist_ok=False)
                        (path / 'frames').mkdir()
                        handles = {name: (path / name).open('w', encoding='utf-8', newline='')
                                   for name in ('frames.csv', 'per_frame.jsonl', 'events.jsonl')}
                        writer = csv.DictWriter(handles['frames.csv'], fieldnames=[
                            'frame_idx', 'perf_t', 'utc', 'phase', 'c1_instruction', 'c1_step', 'c2_sentence_id'])
                        writer.writeheader()
                        contexts[sid] = (path, handles, writer)
                    path, handles, writer = contexts[sid]
                    if q is self.images:
                        _, row, frame = item
                        if not cv2.imwrite(str(path / 'frames' / f"{row['frame_idx']:06d}.jpg"),
                                           frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                            raise OSError('JPEG encoder returned failure')
                        state['frames_written'] += 1
                        writer.writerow(row)
                    else:
                        _, kind, value = item
                        if kind == 'frame_dropped':
                            writer.writerow(value)
                        elif kind == 'audio':
                            from c2_voice import write_mono_pcm16_wav
                            write_mono_pcm16_wav(path / 'audio.wav', value)
                        else:
                            if kind == 'eval':
                                value, frame = value
                                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                value['brightness_full'] = float(gray.mean())
                                value['brightness_face'] = None
                                box = value['bbox']
                                if box:
                                    x, y, w, h = map(int, box)
                                    crop = gray[max(0,y):max(0,y+h), max(0,x):max(0,x+w)]
                                    if crop.size:
                                        value['brightness_face'] = float(crop.mean())
                            name = 'per_frame.jsonl' if kind == 'eval' else 'events.jsonl'
                            handles[name].write(json.dumps(value, ensure_ascii=False) + '\n')
                    q.task_done()
                if not worked:
                    self.stop.wait(.01)
        except Exception as exc:
            self.disabled = True
            print(f'[WARN] recording disabled: {exc}', file=sys.stderr)
        finally:
            for sid, (path, handles, _) in contexts.items():
                try:
                    for handle in handles.values():
                        handle.close()
                    state = self.states[sid]
                    # Mark only completed PAD windows, never abandoned partial windows.
                    closed = set()
                    window_medians = {}
                    with (path / 'events.jsonl').open(encoding='utf-8') as events:
                        for line in events:
                            event = json.loads(line)
                            if event['event'] == 'window_close':
                                closed.add(event['window_id'])
                                window_medians[event['window_id']] = event.get('pad_hypoc_median')
                    original = path / 'per_frame.jsonl'
                    temporary = path / 'per_frame.finalizing'
                    with original.open(encoding='utf-8') as src, temporary.open('w', encoding='utf-8') as dst:
                        for line in src:
                            row = json.loads(line)
                            row.update(state['hypoc_scores'].get(str(row.get('frame_idx')), {}))
                            row['pad_hypoc_median'] = window_medians.get(row.get('window_id'))
                            row['in_pad_window'] = row.get('window_id') in closed
                            dst.write(json.dumps(row) + '\n')
                    temporary.replace(original)
                    timeline = path / 'frames.csv'
                    with timeline.open(encoding='utf-8', newline='') as src:
                        reader = csv.DictReader(src)
                        fields = reader.fieldnames
                        rows = sorted(reader, key=lambda r: int(r['frame_idx']))
                    with timeline.open('w', encoding='utf-8', newline='') as dst:
                        writer = csv.DictWriter(dst, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    elapsed = (state['last_perf'] or 0) - (state['first_perf'] or 0)
                    meta_state = {k: v for k, v in state.items() if k != "hypoc_scores"}
                    meta = dict(self.base_meta, **meta_state, git_hash=version, code_sha256=versions,
                        fps_measured=(state['frames_received']-1)/elapsed if elapsed > 0 else 0,
                        recording_failed=self.disabled,
                        complete=state['finished'] and not self.disabled and not state['dropped_metadata_count'])
                    (path / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
                    print(f"[RECORD] {sid}: dropped frames={state['dropped_frame_count']} "
                          f"metadata={state['dropped_metadata_count']}", file=sys.stderr)
                except Exception as exc:
                    print(f'[WARN] recording finalization failed: {exc}', file=sys.stderr)


class RecordingFrameReader(LatestFrameReader):
    """Keep LatestFrameReader's type and freshness/wait semantics (C1 uses them)."""
    def __init__(self, *args, observer, **kwargs):
        self.record_observer = observer
        self._record_lock = threading.Lock()
        self._last_recorded_seq = None
        super().__init__(*args, **kwargs)

    def _observe(self, result):
        # 12-11: record each camera frame once. read() returns the newest frame
        # again when no new one has arrived; recording it again duplicated JPEGs
        # (12-09 audit: 120 jpg = 11 unique) and biased offline medians.
        if result[0] and result[1] is not None:
            seq = result[2] if len(result) > 2 else None
            with self._record_lock:
                if seq is not None and seq == self._last_recorded_seq:
                    return result
                self._last_recorded_seq = seq
            observer_call(self.record_observer, 'frame', result[1])
        return result

    def read(self):
        return self._observe(super().read())

    def wait_for_new_frame(self, *args, **kwargs):
        return self._observe(super().wait_for_new_frame(*args, **kwargs))
