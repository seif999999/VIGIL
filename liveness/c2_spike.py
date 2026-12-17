"""Phase 0 only: standalone voice/landmark feasibility measurement.

No authentication decisions, live gallery writes, PAD/identity changes or TTS.
Run --help. Raw webcam/audio recordings stay in the explicit --out directory.
Lip/audio correlation is exploratory and is NOT replay protection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import os
import json
from pathlib import Path
import threading
import time
import uuid
import wave

_CUDA_DLL_HANDLES = []


def configure_cuda_libraries():
    """Expose additive NVIDIA wheels to Windows' lazy CUDA DLL loader.

    Changes only this process, never the machine PATH or installed versions.
    Directory handles must remain alive for the duration of model inference.
    """
    if os.name != 'nt':
        return []
    directories = []
    for package in ('nvidia-cublas-cu12', 'nvidia-cudnn-cu12', 'nvidia-cuda-nvrtc-cu12'):
        try:
            distribution = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        for item in distribution.files or ():
            if str(item).lower().endswith('.dll'):
                folder = str(Path(distribution.locate_file(item)).resolve().parent)
                if folder not in directories:
                    directories.append(folder)
    for folder in directories:
        _CUDA_DLL_HANDLES.append(os.add_dll_directory(folder))
    current = os.environ.get('PATH', '').split(os.pathsep)
    os.environ['PATH'] = os.pathsep.join(directories + [p for p in current if p not in directories])
    return directories

import cv2
import numpy as np
import onnxruntime as ort

from c2_sentences import CHALLENGES, ENROLLMENT, normalize, wer

RATE = 16000
BLOCK = 480  # WebRTC VAD requires 10/20/30 ms PCM frames.
# Spike analysis operating points. Live C2 uses C2Config.
OPERATING_POINT_NOT_CALIBRATED = {
    'challenge_wer_max': 0.0, 'enrollment_wer_max': 0.20,
    'speaker_cosine_min': 0.65,
    'lip_correlation_min': 0.35, 'speech_ms_min': 1500,
    'lip_max_lag_ms': 300,
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def unit(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(x))
    if not np.isfinite(x).all() or norm < 1e-8:
        raise ValueError('Invalid speaker embedding')
    return x / norm


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return None if not len(v) else {'n': len(v), 'min': float(v.min()),
                                  'median': float(np.median(v)),
                                  'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def speech_mask(audio):
    import webrtcvad
    vad = webrtcvad.Vad(2)
    pcm = np.clip(audio * 32768, -32768, 32767).astype('<i2')
    start = time.perf_counter()
    mask = np.array([vad.is_speech(pcm[i:i + BLOCK].tobytes(), RATE)
                     for i in range(0, len(pcm) - BLOCK + 1, BLOCK)], dtype=bool)
    return mask, (time.perf_counter() - start) * 1000


def lip_score(mouth_t, mouth, audio_t, audio, max_gap=0.15, max_lag_ms=300, lag_center_ms=0):
    """RMS correlation, searching +-300 ms. Positive lag samples audio later.

    No interpolation across missing-face/large camera gaps. At least 1.5 seconds
    of real common support; constant mouth/audio is invalid, never a zero pass.
    """
    mt, mv = np.asarray(mouth_t), np.asarray(mouth)
    at, av = np.asarray(audio_t), np.asarray(audio)
    if len(mt) < 15 or len(at) < 30:
        return {'score': None, 'lag_ms': None, 'reason': 'insufficient_samples'}
    good = np.isfinite(mv)
    if good.sum() < 15:
        return {'score': None, 'lag_ms': None, 'reason': 'face_lost'}
    valid_t = mt[good]
    if np.any(np.diff(valid_t) > max_gap):
        return {'score': None, 'lag_ms': None, 'reason': 'camera_or_face_gap'}
    hop, size = 160, 400
    starts = np.arange(0, len(av) - size + 1, hop)
    if not len(starts):
        return {'score': None, 'lag_ms': None, 'reason': 'no_audio'}
    rms = np.array([np.sqrt(np.mean(av[s:s + size] ** 2)) for s in starts])
    rt = at[starts + size // 2]
    best = None
    lag_limit = max_lag_ms / 1000.0
    center = lag_center_ms / 1000.0
    for lag in np.arange(center - lag_limit, center + lag_limit + .001, 0.01):
        keep = good & (mt + lag >= rt[0]) & (mt + lag <= rt[-1])
        if keep.sum() < 15 or np.ptp(mt[keep]) < 1.5:
            continue
        a, b = mv[keep], np.interp(mt[keep] + lag, rt, rms)
        if np.std(a) < 1e-5 or np.std(b) < 1e-7:
            continue
        score = float(np.corrcoef(a, b)[0, 1])
        if np.isfinite(score) and (best is None or score > best['score']):
            best = {'score': score, 'lag_ms': round(float(lag * 1000)), 'reason': None,
                    'paired_frames': int(keep.sum())}
    return best or {'score': None, 'lag_ms': None, 'reason': 'flat_or_short_signal'}


def ort_options():
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.inter_op_num_threads = 1
    return o


class Models:
    def __init__(self, assets, device='cpu', with_face=True, *, model_name='small.en',
                 beam_size=5, cpu_threads=2):
        if device == 'cuda':
            configure_cuda_libraries()
        import kaldi_native_fbank as knf
        from faster_whisper import WhisperModel
        self.knf = knf
        self.device = device
        self.beam_size = beam_size
        print(f'Loading ASR ({device})...', flush=True)
        t = time.perf_counter()
        self.asr = WhisperModel(str(assets / model_name), device=device,
                               compute_type='int8' if device == 'cpu' else 'int8_float16',
                               cpu_threads=cpu_threads, num_workers=1, local_files_only=True)
        self.asr_load_ms = (time.perf_counter() - t) * 1000
        print('Loading speaker ONNX...', flush=True)
        t = time.perf_counter()
        self.speaker = ort.InferenceSession(str(assets / 'speaker.onnx'),
                                            sess_options=ort_options(), providers=['CPUExecutionProvider'])
        self.speaker_load_ms = (time.perf_counter() - t) * 1000
        if with_face:
            print('Loading face detector and landmarks...', flush=True)
            from insightface.model_zoo.landmark import Landmark
            from face_bridge import load_face_detector_module
            detector_module = load_face_detector_module()
            # Supply a bounded-thread session to the existing SCRFD implementation.
            # Avoid default ORT thread pools competing with the parallel PAD eval.
            from insightface.model_zoo.scrfd import SCRFD
            detection_session = ort.InferenceSession(str(detector_module.DEFAULT_MODEL_PATH),
                                                     sess_options=ort_options(),
                                                     providers=['CPUExecutionProvider'])
            self.detector = SCRFD(str(detector_module.DEFAULT_MODEL_PATH), session=detection_session)
            self.detector.prepare(-1, det_thresh=.5)
            session = ort.InferenceSession(str(assets / '2d106det.onnx'),
                                           sess_options=ort_options(), providers=['CPUExecutionProvider'])
            self.landmark = Landmark(str(assets / '2d106det.onnx'), session=session)

    def transcribe(self, audio):
        t = time.perf_counter()
        segments, _ = self.asr.transcribe(audio, language='en', beam_size=self.beam_size,
                                          condition_on_previous_text=False,
                                          vad_filter=False)  # explicit WebRTC VAD; no Torch
        text = ' '.join(s.text.strip() for s in segments)
        return text, (time.perf_counter() - t) * 1000

    def embedding(self, audio):
        # Match upstream infer_onnx.py: 16k PCM scale, 80 bins, 25/10 ms,
        # Hamming, dither=0, subtract per-bin utterance mean, no CVN.
        t = time.perf_counter()
        opts = self.knf.FbankOptions()
        opts.frame_opts.samp_freq = RATE
        opts.frame_opts.frame_length_ms = 25
        opts.frame_opts.frame_shift_ms = 10
        opts.frame_opts.dither = 0
        opts.frame_opts.window_type = 'hamming'
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = 80
        opts.mel_opts.debug_mel = False
        opts.use_energy = False
        fbank = self.knf.OnlineFbank(opts)
        fbank.accept_waveform(RATE, (audio * 32768).tolist())
        fbank.input_finished()
        if fbank.num_frames_ready < 50:
            raise ValueError('Too little audio for speaker embedding')
        feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        feats = (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)[None]
        feature_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        emb = self.speaker.run(None, {self.speaker.get_inputs()[0].name: feats})[0]
        return unit(emb), feature_ms, (time.perf_counter() - t) * 1000

    def mouth(self, frame):
        from insightface.app.common import Face
        t = time.perf_counter()
        boxes, _ = self.detector.detect(frame, input_size=(640, 640), det_thresh=.5)
        det_ms = (time.perf_counter() - t) * 1000
        count = 0 if boxes is None else len(boxes)
        if count != 1:
            return None, count, det_ms, None
        face = Face(bbox=np.asarray(boxes[0, :4], dtype=np.float32))
        t = time.perf_counter()
        points = self.landmark.get(frame, face)
        elapsed = (time.perf_counter() - t) * 1000
        # InsightFace 106 topology: inner lip centers 62/60; corners 52/61.
        width = np.linalg.norm(points[52] - points[61])
        opening = np.linalg.norm(points[62] - points[60]) / max(float(width), 1e-6)
        return float(opening), 1, det_ms, elapsed


def safe_out(path):
    path = path.resolve()
    # Reject auth logging/calibration locations, including junction resolution.
    lowered = [part.lower() for part in path.parts]
    if 'attempt_logs' in lowered or 'identity_calibration' in lowered:
        raise ValueError('Refusing authentication log/calibration output directory')
    path.mkdir(parents=True, exist_ok=True)
    return path


def record(args):
    import sounddevice as sd
    import webrtcvad
    out = safe_out(args.out)
    pool = ENROLLMENT if args.role == 'enroll' else CHALLENGES
    selected = list(range(len(pool))) if args.role == 'enroll' else list(range(args.count))
    sd.check_input_settings(device=args.mic, channels=1, dtype='int16', samplerate=RATE)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera; close other camera applications')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(8):
            cap.read()
        for index in selected:
            target = pool[index]
            print(f'\n{args.person} / {args.role} / {index + 1}: {target}', flush=True)
            input('Press Enter when ready; then read the sentence once in your normal voice. ')
            ident = uuid.uuid4().hex[:12]
            stem = out / ident
            frames, chunks, statuses = [], [], []
            vad = webrtcvad.Vad(2)
            done = threading.Event()
            seen, silence, speech_ms = False, 0, 0
            clock_offset = 0.0

            def callback(indata, count, ti, status):
                nonlocal seen, silence, speech_ms
                # Both tracks use perf_counter, with ADC timestamps translated
                # from PortAudio's clock (do not use callback arrival as ADC time).
                stamp = float(ti.inputBufferAdcTime) + clock_offset
                chunks.append((stamp, indata.copy()))
                if ti.inputBufferAdcTime <= 0:
                    statuses.append('invalid_adc_timestamp')
                if status:
                    statuses.append(str(status))
                voiced = vad.is_speech(indata.tobytes(), RATE)
                if voiced:
                    seen, silence = True, 0
                    speech_ms += 30
                elif seen:
                    silence += 30
                if (seen and silence >= 800) or len(chunks) * 30 >= 8000:
                    done.set()

            writer = None
            stream = sd.InputStream(samplerate=RATE, blocksize=BLOCK, channels=1,
                                    dtype='int16', device=args.mic, callback=callback)
            try:
                clock_offset = time.perf_counter() - stream.time
                started = time.perf_counter()
                utc = datetime.now(timezone.utc).isoformat()
                stream.start()
                while not done.is_set() and time.perf_counter() - started < 9:
                    t0 = time.perf_counter()
                    ok, image = cap.read()
                    t1 = time.perf_counter()
                    if not ok:
                        raise RuntimeError('Camera capture failed')
                    if writer is None:
                        writer = cv2.VideoWriter(str(stem.with_suffix('.avi')),
                                                 cv2.VideoWriter_fourcc(*'MJPG'), 30,
                                                 (image.shape[1], image.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError('Cannot create recording video')
                    writer.write(image)  # raw, no HUD burnt into model input
                    frames.append({'t': (t0 + t1) / 2, 'read_ms': (t1 - t0) * 1000})
                    display = image.copy()
                    for y, line in enumerate([target[:65], target[65:], 'Read now. Esc cancels.']):
                        cv2.putText(display, line, (10, 25 + y * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.52, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.imshow('C2 Phase 0 recording', display)
                    if cv2.waitKey(1) & 255 == 27:
                        raise KeyboardInterrupt
            finally:
                stream.stop()
                stream.close()
                if writer is not None:
                    writer.release()
            if not chunks or not frames:
                raise RuntimeError('No audio/video captured')
            samples = np.concatenate([x[1] for x in chunks]).reshape(-1)
            with wave.open(str(stem.with_suffix('.wav')), 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes(samples.astype('<i2').tobytes())
            write_json(stem.with_suffix('.json'), {
                'schema': 'c2_spike_capture_v1', 'id': ident, 'person': args.person,
                'role': args.role, 'sentence_id': index + 1, 'target': target, 'utc': utc,
                'audio_blocks': [{'t': t, 'n': len(a)} for t, a in chunks],
                'frames': frames, 'speech_ms_live': speech_ms, 'audio_statuses': statuses,
                'timing_note': 'audio ADC clock translated to perf_counter; video host read midpoint; camera hardware latency uncalibrated',
                'video': stem.with_suffix('.avi').name, 'audio': stem.with_suffix('.wav').name})
            print(f'Saved {ident}: speech={speech_ms} ms. Metadata: {stem.with_suffix(".json")}', flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def read_audio(path):
    with wave.open(str(path), 'rb') as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, RATE):
            raise ValueError('Expected 16 kHz mono PCM16 WAV')
        return np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768


def analyze(args):
    out = safe_out(args.out)
    captures = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('*.json'))
                if p.name not in ('results.json', 'benchmark.json')]
    captures = [c for c in captures if c.get('schema') == 'c2_spike_capture_v1']
    if not captures:
        raise ValueError('No recordings. Run record first.')
    models = Models(args.assets, args.device, beam_size=getattr(args, 'beam_size', 5))
    rows, tracks = [], {}
    for c in captures:
        audio = read_audio(out / c['audio'])
        blocks = c['audio_blocks']
        audio_t = np.concatenate([b['t'] + np.arange(b['n']) / RATE for b in blocks])
        if len(audio_t) != len(audio):
            raise ValueError('Audio timestamp/sample count mismatch')
        timing_ok = all(abs(blocks[i]['t'] - blocks[i-1]['t'] - blocks[i-1]['n']/RATE) < .015
                        for i in range(1, len(blocks))) and not c['audio_statuses']
        mask, vad_ms = speech_mask(audio)
        speech_ms = int(mask.sum()) * 30
        voiced = np.flatnonzero(mask)
        if len(voiced):
            # Contiguous speech span retains natural pauses; avoid splicing.
            speech_audio = audio[max(0, voiced[0]*BLOCK - 1600):min(len(audio), (voiced[-1]+1)*BLOCK + 1600)]
            text, asr_ms = models.transcribe(speech_audio)
            emb, feature_ms, speaker_ms = models.embedding(speech_audio)
        else:
            text, asr_ms, emb, feature_ms, speaker_ms = '', 0.0, None, None, None
        mt, mouth, counts, det_ms, lm_ms = [], [], [], [], []
        cap = cv2.VideoCapture(str(out / c['video']))
        try:
            for f in c['frames']:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Video frame count mismatch')
                opening, count, dms, lms = models.mouth(frame)
                mt.append(f['t'] - audio_t[0])
                mouth.append(float('nan') if opening is None else opening)
                counts.append(count)
                det_ms.append(dms)
                if lms is not None:
                    lm_ms.append(lms)
            if cap.read()[0]:
                raise ValueError('Extra video frames without timestamps')
        finally:
            cap.release()
        rel_audio_t = audio_t - audio_t[0]
        lips = lip_score(mt, mouth, rel_audio_t, audio)
        if not timing_ok or any(n != 1 for n in counts):
            lips = {'score': None, 'lag_ms': None,
                    'reason': 'audio_timing_invalid' if not timing_ok else 'face_count_invalid'}
        word_error = wer(c['target'], text)
        quality = (emb is not None
                   and word_error <= OPERATING_POINT_NOT_CALIBRATED['enrollment_wer_max']
                   and speech_ms >= OPERATING_POINT_NOT_CALIBRATED['speech_ms_min']
                   and timing_ok)
        row = {'id': c['id'], 'person': c['person'], 'role': c['role'],
               'sentence_id': c['sentence_id'], 'target': c['target'],
               'asr_text': text, 'wer': word_error, 'speech_ms': speech_ms,
               'duration_s': len(audio) / RATE, 'voice_quality_ok': quality,
               'embedding': None if emb is None else emb.tolist(), 'lip_sync': lips,
               'faces': {str(n): counts.count(n) for n in set(counts)},
               'audio_timing_ok': timing_ok,
               'latency_ms': {'asr': asr_ms, 'speaker_features': feature_ms,
                              'speaker_onnx': speaker_ms, 'vad': vad_ms,
                              'scrfd_frame': stats(det_ms), 'landmark_frame': stats(lm_ms)}}
        rows.append(row)
        tracks[c['id']] = (np.array(mt), np.array(mouth), rel_audio_t, audio)
        print(json.dumps({k: v for k, v in row.items() if k != 'embedding'}), flush=True)
    centroids = {}
    for person in sorted({r['person'] for r in rows}):
        # Re-recording one sentence cannot substitute for five distinct ones.
        enrollment_by_sentence = {r['sentence_id']: r['embedding'] for r in rows
                                  if r['person'] == person and r['role'] == 'enroll'
                                  and r['voice_quality_ok']}
        enrollment = list(enrollment_by_sentence.values())
        if len(enrollment) >= 5:
            centroids[person] = unit(np.mean(enrollment, axis=0))
    mismatch, shifted = [], []
    for row in rows:
        if row['role'] != 'challenge':
            continue  # enrollment never scored against its own centroid
        emb = row['embedding']
        row['claimed_user'] = args.claimed_user
        row['speaker_vs_claimed'] = (None if emb is None or args.claimed_user not in centroids
                                    else float(unit(emb) @ centroids[args.claimed_user]))
        others = {u: float(unit(emb) @ v) for u, v in centroids.items()
                  if emb is not None and u != args.claimed_user}
        row['speaker_best_other'] = (None if not others else
                                     {'user': max(others, key=others.get), 'score': max(others.values())})
        print(json.dumps({'id': row['id'], 'person': row['person'],
                          'speaker_vs_claimed': row['speaker_vs_claimed'],
                          'speaker_best_other': row['speaker_best_other']}), flush=True)
        mt, mv, at, av = tracks[row['id']]
        if row['lip_sync']['score'] is not None:
            for shift in (-.7, .7):
                score = lip_score(mt, mv, at + shift, av)
                shifted.append({'video': row['id'], 'audio': row['id'], 'shift_s': shift, **score})
            for other in rows:
                if other['id'] == row['id'] or other['role'] != 'challenge':
                    continue
                _, _, oat, oav = tracks[other['id']]
                score = lip_score(mt, mv, oat + .7, oav)
                mismatch.append({'video': row['id'], 'audio': other['id'], 'shift_s': .7, **score})
    genuine = [r for r in rows if r['role'] == 'challenge' and r['person'] == args.claimed_user]
    impostors = [r for r in rows if r['role'] == 'challenge' and r['person'] != args.claimed_user]
    result = {'schema': 'c2_spike_analysis_v1', 'claimed_user': args.claimed_user,
              'threshold_status': 'OPERATING_POINT_NOT_CALIBRATED',
              'candidate_thresholds': OPERATING_POINT_NOT_CALIBRATED,
              'enrolled_people_with_5_quality_utterances': sorted(centroids),
              'ranges': {'genuine_speaker': stats([r.get('speaker_vs_claimed') for r in genuine]),
                         'other_person_speaker': stats([r.get('speaker_vs_claimed') for r in impostors]),
                         'genuine_lips': stats([r['lip_sync']['score'] for r in genuine]),
                         'shifted_same_audio_lips': stats([r['score'] for r in shifted]),
                         'mismatched_other_audio_lips': stats([r['score'] for r in mismatch])},
              'utterances': rows, 'shift_controls': shifted, 'mismatch_controls': mismatch,
              'limitations': ['Not an authentication system; no PAD or face identity checks in Phase 0.',
                              'Audio/video hardware latency uncalibrated; video timestamps are host estimates.',
                              'Max-lag RMS correlation cannot prove speaker-face binding or block replay.',
                              'Speaker identity is self-labeled for data collection, not linked to face gallery.',
                              'No calibrated thresholds or attack performance claims.']}
    write_json(out / 'results.json', result)
    print(json.dumps(result['ranges'], indent=2), flush=True)


def benchmark(args):
    import ctranslate2
    import sounddevice as sd
    result = {'schema': 'c2_spike_benchmark_v1', 'utc': datetime.now(timezone.utc).isoformat(),
              'packages': {n: metadata.version(n) for n in
                           ['faster-whisper', 'ctranslate2', 'onnxruntime', 'insightface',
                            'numpy', 'sounddevice', 'webrtcvad-wheels', 'kaldi-native-fbank']},
              'ort_providers': ort.get_available_providers(), 'audio_devices': str(sd.query_devices())}
    try:
        result['cuda_devices'] = ctranslate2.get_cuda_device_count()
        result['cuda_compute_types'] = sorted(ctranslate2.get_supported_compute_types('cuda'))
    except Exception as error:
        result['cuda_probe_error'] = repr(error)
    models = Models(args.assets, 'cpu')
    print('Running public-speech CPU benchmark...', flush=True)
    import av
    container = av.open(str(args.assets / 'jfk.flac'))
    resampler = av.AudioResampler(format='flt', layout='mono', rate=RATE)
    arrays = []
    for frame in container.decode(audio=0):
        arrays.extend(x.to_ndarray().reshape(-1) for x in resampler.resample(frame))
    arrays.extend(x.to_ndarray().reshape(-1) for x in resampler.resample(None))
    container.close()
    audio = np.concatenate(arrays).astype(np.float32)
    target = 'And so my fellow Americans ask not what your country can do for you ask what you can do for your country'
    texts, asr_times, features, speakers, vad_times, landmark_times, det_times = [], [], [], [], [], [], []
    for iteration in range(3):
        text, elapsed = models.transcribe(audio)
        texts.append(text)
        asr_times.append(elapsed)
        _, fm, sm = models.embedding(audio)
        features.append(fm)
        speakers.append(sm)
        mask, vm = speech_mask(audio)
        vad_times.append(vm)
        print(f'CPU iteration {iteration + 1}: ASR={elapsed:.1f} ms, speaker={sm:.1f} ms', flush=True)
    from insightface.app.common import Face
    blank = np.full((480, 640, 3), 127, dtype=np.uint8)
    for _ in range(21):
        t = time.perf_counter()
        models.detector.detect(blank, input_size=(640, 640), det_thresh=.5)
        det_times.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        models.landmark.get(blank, Face(bbox=np.array([180, 80, 460, 400], dtype=np.float32)))
        landmark_times.append((time.perf_counter() - t) * 1000)
    result.update({'fixture': 'OpenAI whisper tests/jfk.flac, public English speech; NOT user biometric evaluation',
                   'fixture_duration_s': len(audio)/RATE, 'target': target, 'asr_text': texts,
                   'wer': [wer(target, t) for t in texts],
                   'load_ms': {'asr_cpu': models.asr_load_ms, 'speaker': models.speaker_load_ms},
                   'latency_ms': {'asr_cpu_first': asr_times[0], 'asr_cpu_warm': stats(asr_times[1:]),
                                  'speaker_features': stats(features), 'speaker_onnx': stats(speakers),
                                  'vad': stats(vad_times), 'scrfd_blank_warm': stats(det_times[1:]),
                                  'landmark_blank_warm': stats(landmark_times[1:])},
                   'biometric_ranges': None,
                   'timing_note': 'CPU timings may be affected by concurrent eval; no GPU contention measurements.',
                   'visual_benchmark_note': 'Blank-image model smoke timings only; not real-face accuracy or tracking.'})
    try:
        gpu = Models(args.assets, 'cuda', with_face=False)
        text, elapsed = gpu.transcribe(audio)
        result['cuda_asr'] = {'success': True, 'text': text, 'wer': wer(target, text), 'ms': elapsed}
    except Exception as error:
        result['cuda_asr'] = {'success': False, 'error': repr(error), 'fallback': 'cpu int8'}
    out = safe_out(args.out)
    write_json(out / 'benchmark.json', result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path(__file__).resolve().parent / 'c2_spike_assets')
    parser.add_argument('--out', type=Path, required=True, help='Dedicated spike directory; never real auth logs')
    sub = parser.add_subparsers(dest='command', required=True)
    rec = sub.add_parser('record', help='Interactive webcam+16k mono mic capture; no model processing')
    rec.add_argument('--person', required=True, help='Pseudonymous speaker label')
    rec.add_argument('--role', choices=['enroll', 'challenge'], required=True)
    rec.add_argument('--count', type=int, choices=range(1, 31), default=6)
    rec.add_argument('--camera', type=int, default=0)
    rec.add_argument('--mic', type=int, default=None)
    ana = sub.add_parser('analyze', help='Process recordings; independent spike enrollment, held-out comparisons')
    ana.add_argument('--claimed-user', required=True)
    ana.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    sub.add_parser('benchmark', help='CPU/CUDA public-fixture smoke and synthetic-image latency; no camera use')
    sub.add_parser('devices', help='List microphone devices without recording')
    args = parser.parse_args()
    if args.command == 'record':
        record(args)
    elif args.command == 'analyze':
        analyze(args)
    elif args.command == 'benchmark':
        benchmark(args)
    else:
        import sounddevice as sd
        print(sd.query_devices())


if __name__ == '__main__':
    main()
