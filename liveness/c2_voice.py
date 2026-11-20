"""Research C2 voice challenge; thresholds are OPERATING_POINT_NOT_CALIBRATED.

No gallery or log writes occur here. Lip/RMS correlation is an alignment
heuristic, not proof that the visible face produced the audio.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from c2_sentences import CHALLENGES as CHALLENGE_SENTENCES
from c2_sentences import ENROLLMENT as ENROLLMENT_SENTENCES
from c2_sentences import normalize as normalize_text, wer
from c2_spike import (
                      Models, RATE, BLOCK, configure_cuda_libraries, lip_score, ort_options, speech_mask, unit)
from facenet_identity import MATCH_THRESHOLD, match_identity
from research_e2e_pad import FROZEN_PAD_SPOOF_MIN

ASSETS = Path(__file__).resolve().parent / 'c2_spike_assets'


@dataclass(frozen=True)
class C2Config:
    status: str = 'OPERATING_POINT_NOT_CALIBRATED'
    challenge_wer_max: float = 0.0
    enrollment_wer_max: float = 0.20
    speaker_cosine_min: float = 0.65
    lip_correlation_min: float = 0.35
    speech_ms_min: int = 1500
    max_record_s: float = 8.0
    end_silence_s: float = 0.8
    max_lip_lag_ms: int = 300
    max_frame_gap_s: float = 0.5
    min_face_frames: int = 5
    analysis_timeout_s: float = 30.0
    enrollment_min_utterances: int = 5
    enrollment_retries: int = 2


CONFIG = C2Config()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@dataclass(frozen=True)
class Sentence:
    id: int
    text: str


class SentencePicker:
    """Cryptographic choice without repeats in a session or consecutive user sessions."""
    def __init__(self):
        self._last_by_user: dict[str, int] = {}

    def pick(self, user_id: str, used: set[int], *, rng=None) -> Sentence:
        candidates = [i for i in range(1, len(CHALLENGE_SENTENCES) + 1)
                      if i not in used and i != self._last_by_user.get(user_id)]
        if not candidates:
            raise ValueError('challenge_sentence_pool_exhausted')
        index = (rng or secrets.SystemRandom()).choice(candidates)
        used.add(index)
        self._last_by_user[user_id] = index
        return Sentence(index, CHALLENGE_SENTENCES[index - 1])


_PICKER = SentencePicker()


def pick_challenge_sentence(user_id: str, rng=None, *, used: set[int] | None = None) -> Sentence:
    return _PICKER.pick(user_id, used if used is not None else set(), rng=rng)


def voice_centroid(record: dict[str, Any] | None) -> np.ndarray | None:
    if not record:
        return None
    try:
        value = record.get('voice_centroid')
        if value is None:
            return None
        centroid = unit(value)
        # The selected WeSpeaker model has a 256-dimensional output.
        if centroid.size != 256 or int(record.get('voice_valid_utterances', 0)) < CONFIG.enrollment_min_utterances:
            return None
        return centroid
    except (ValueError, TypeError, OverflowError):
        return None


@dataclass(frozen=True)
class FaceObservation:
    t: float
    face_count: int
    pad_real: float | None = None
    pad_spoof: float | None = None
    identity: str | None = None
    l2: float | None = None
    mouth: float | None = None
    error: str = ''
    timings_ms: dict[str, float] = field(default_factory=dict)


def face_failure(observation: FaceObservation, expected_user: str) -> str:
    if observation.face_count > 1:
        return 'multiple_faces'
    if observation.face_count != 1:
        return 'face_lost'
    if observation.pad_spoof is not None and math.isfinite(observation.pad_spoof) and observation.pad_spoof >= FROZEN_PAD_SPOOF_MIN:
        return 'pad_spoof'
    if observation.error or any(v is None or not math.isfinite(v) for v in
                                (observation.t, observation.pad_real, observation.pad_spoof, observation.l2)):
        return 'face_evidence_unavailable'
    if not expected_user or observation.identity != expected_user or observation.l2 >= MATCH_THRESHOLD:
        return 'identity_mismatch'
    return ''


@dataclass
class VoiceCapture:
    audio: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    audio_t: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    faces: list[FaceObservation] = field(default_factory=list)
    issued_utc: str = ''
    issued_t: float = 0.0
    response_start_utc: str = ''
    response_end_utc: str = ''
    response_start_t: float | None = None
    response_end_t: float | None = None
    speech_ms: int = 0
    ended_by_silence: bool = False
    fail_reason: str = ''
    error: str = ''


@dataclass(frozen=True)
class C2Result:
    passed: bool = False
    fail_reason: str = ''
    sentence_id: int | None = None
    sentence: str = ''
    issued_utc: str = ''
    response_start_utc: str = ''
    response_end_utc: str = ''
    asr_text: str = ''
    wer: float | None = None
    speaker_score: float | None = None
    speaker_best_other: str | None = None
    speaker_best_other_score: float | None = None
    lipsync_score: float | None = None
    lipsync_lag_ms: int | None = None
    speech_ms: int = 0
    pad_median: float | None = None
    l2_median: float | None = None
    words_ok: bool = False
    speaker_ok: bool = False
    lipsync_ok: bool = False
    face_ok: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str = ''
    threshold_status: str = CONFIG.status

    def log_fields(self) -> dict[str, Any]:
        fields = {f'c2_{key}': value for key, value in asdict(self).items()}
        fields['c2_triggered'] = True
        fields['c2_decision'] = 'ACCEPT' if self.passed else 'DENY'
        fields['c2_ms'] = self.timings_ms.get('total', 0.0)
        return fields


C2_LOG_DEFAULTS = C2Result().log_fields()
C2_LOG_DEFAULTS['c2_triggered'] = False
C2_LOG_DEFAULTS['c2_decision'] = ''
C2_LOG_DEFAULTS['c2_availability'] = ''


class VoiceEngine(Models):
    def __init__(self, assets: Path = ASSETS, *, device: str = 'auto', model_name: str = 'small.en'):
        if device == 'auto':
            import ctranslate2
            configure_cuda_libraries()
            device = 'cuda' if ctranslate2.get_cuda_device_count() else 'cpu'
        super().__init__(assets, device, with_face=False, model_name=model_name, beam_size=1, cpu_threads=4)
        self._landmark = None
        self._assets = assets

    def mouth_from_bbox(self, frame, bbox) -> float:
        if self._landmark is None:
            import onnxruntime as ort
            from insightface.model_zoo.landmark import Landmark
            path = str(self._assets / '2d106det.onnx')
            session = ort.InferenceSession(path, sess_options=ort_options(), providers=['CPUExecutionProvider'])
            self._landmark = Landmark(path, session=session)
        from insightface.app.common import Face
        points = self._landmark.get(frame, Face(bbox=np.asarray(bbox, dtype=np.float32)))
        width = float(np.linalg.norm(points[52] - points[61]))
        if width < 1 or not np.isfinite(points).all():
            raise ValueError('invalid_mouth_landmarks')
        return float(np.linalg.norm(points[62] - points[60]) / width)


class FaceVerifier:
    """Use the runner's actual detector, PAD, FaceNet and current gallery every frame."""
    def __init__(self, *, engine, detector, fasnet, facenet, gallery, enrollment_index,
                 preprocess='scrfd_align', min_query_embed_norm=2.0):
        self.engine, self.detector, self.fasnet, self.facenet = engine, detector, fasnet, facenet
        self.gallery, self.index = gallery, enrollment_index
        self.preprocess, self.min_query_embed_norm = preprocess, min_query_embed_norm

    def __call__(self, frame, captured_t):
        from research_facenet_evidence import (evaluate_research_facenet_evidence,
                                              evaluate_research_facenet_evidence_scrfd,
                                              match_to_low_norm_gallery_is_invalid)
        from research_facenet_diag import nearest_gallery_hit
        t0 = time.perf_counter()
        try:
            det = self.detector.detect(frame)
            timings = {'scrfd': (time.perf_counter() - t0) * 1000}
            if det.face_count != 1 or not det.faces:
                return FaceObservation(captured_t, det.face_count, timings_ms=timings)
            face = det.faces[0]
            t = time.perf_counter()
            fas = self.fasnet.analyze_full_frame(frame, face.bbox)
            timings['pad'] = (time.perf_counter() - t) * 1000
            if fas.error or (fas.spoof_score_combined is not None and fas.spoof_score_combined >= FROZEN_PAD_SPOOF_MIN):
                return FaceObservation(captured_t, 1, fas.real_score_avg, fas.spoof_score_combined,
                                       error=str(fas.error or ''), timings_ms=timings)
            t = time.perf_counter()
            if self.preprocess == 'scrfd_align':
                evidence = evaluate_research_facenet_evidence_scrfd(
                    frame, face.landmarks, onnx_fwd=self.facenet._onnx_fwd,
                    min_query_embed_norm=self.min_query_embed_norm)
            else:
                from research_facenet_diag import opencv_extract_diag
                x1, y1, x2, y2 = map(int, face.bbox)
                h, w = frame.shape[:2]
                crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                evidence = evaluate_research_facenet_evidence(
                    crop, facenet=self.facenet, opencv_extract_diag_fn=opencv_extract_diag,
                    min_query_embed_norm=self.min_query_embed_norm)
            match = (match_identity(evidence.embedding, self.gallery, enrollment_index=self.index)
                     if evidence.usable_for_match else None)
            error = str(fas.error or '')
            if match is None:
                error = error or evidence.reason
            else:
                hit = nearest_gallery_hit(evidence.embedding, self.index)
                dirty, reason = match_to_low_norm_gallery_is_invalid(
                    gallery_norm=hit.gallery_norm, distance=match.best_distance)
                if dirty:
                    error = reason
            timings['face_identity'] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            mouth = self.engine.mouth_from_bbox(frame, face.bbox)
            timings['mouth_landmark'] = (time.perf_counter() - t) * 1000
            return FaceObservation(captured_t, 1, fas.real_score_avg, fas.spoof_score_combined,
                                   match.best_identity_candidate if match else None,
                                   match.best_distance if match else None, mouth, error, timings)
        except Exception as exc:
            return FaceObservation(captured_t, 1, error=f'{type(exc).__name__}: {exc}')


class AudioRecorder:
    """16 kHz mono PCM16 ADC timestamps; explicitly start only after laptop TTS."""
    def __init__(self, *, mic=None, config=CONFIG, stream_factory=None, clock=time.perf_counter):
        import webrtcvad
        self.vad = webrtcvad.Vad(2)
        self.config, self.mic, self.clock = config, mic, clock
        self.stream_factory = stream_factory
        self.chunks = []
        self.done = threading.Event()
        self.speech_ms = 0
        self.silence_ms = 0
        self.start_t = None
        self.end_t = None
        self.ended_by_silence = False
        self.error = ''
        self.offset = 0.0
        self.stream = None

    def _callback(self, data, count, ti, status):
        try:
            if self.done.is_set():
                return
            if status or ti.inputBufferAdcTime <= 0 or count != BLOCK:
                raise RuntimeError(str(status) or 'invalid_audio_timestamp_or_block')
            stamp = float(ti.inputBufferAdcTime) + self.offset
            if self.chunks and abs(stamp - self.chunks[-1][0] - BLOCK / RATE) > .015:
                raise RuntimeError('audio_clock_gap')
            self.chunks.append((stamp, data.copy().reshape(-1)))
            if self.vad.is_speech(data.tobytes(), RATE):
                if self.start_t is None:
                    self.start_t = stamp
                self.end_t = stamp + count / RATE
                self.speech_ms += 30
                self.silence_ms = 0
            elif self.start_t is not None:
                self.silence_ms += 30
            if self.start_t is not None and self.silence_ms >= self.config.end_silence_s * 1000:
                self.ended_by_silence = True
                self.done.set()
            elif len(self.chunks) * BLOCK / RATE >= self.config.max_record_s:
                self.done.set()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.done.set()

    def start(self):
        if self.stream_factory is None:
            import sounddevice as sd
            sd.check_input_settings(device=self.mic, channels=1, dtype='int16', samplerate=RATE)
            factory = sd.InputStream
        else:
            factory = self.stream_factory
        self.stream = factory(samplerate=RATE, blocksize=BLOCK, channels=1,
                              dtype='int16', device=self.mic, callback=self._callback)
        self.offset = self.clock() - self.stream.time
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream.close()
                self.stream = None

    def samples(self):
        if not self.chunks:
            return np.empty(0, np.float32), np.empty(0, np.float64)
        audio = np.concatenate([a for _, a in self.chunks]).astype(np.float32) / 32768
        times = np.concatenate([stamp + np.arange(len(a)) / RATE for stamp, a in self.chunks])
        return audio, times


def capture_response(*, read_frame, observe_frame, show_frame, expected_user,
                     issued_t, issued_utc, response_open_t, mic=None, stop_check=lambda: False,
                     config=CONFIG, recorder_factory=AudioRecorder, clock=time.perf_counter):
    """Consume only fresh frames; check every consumed frame while recording.

    Caller must show the sentence, finish TTS, then invoke this function.
    read_frame returns (ok, frame, token, host_capture_t), never buffered copies.
    """
    capture = VoiceCapture(issued_t=issued_t, issued_utc=issued_utc)
    recorder = recorder_factory(mic=mic, config=config, clock=clock)
    last_token = None
    last_frame_t = response_open_t
    try:
        recorder.start()
        deadline = clock() + config.max_record_s + .25
        while not recorder.done.is_set():
            if stop_check():
                capture.fail_reason = 'cancelled'
                break
            if clock() >= deadline:
                break
            ok, frame, token, captured_t = read_frame()
            if not ok or frame is None or token == last_token:
                if clock() - last_frame_t > config.max_frame_gap_s:
                    capture.fail_reason = 'face_lost'
                    break
                time.sleep(.005)
                continue
            if captured_t < response_open_t:
                continue
            last_token, last_frame_t = token, captured_t
            observation = observe_frame(frame, captured_t)
            capture.faces.append(observation)
            reason = face_failure(observation, expected_user)
            if reason:
                capture.fail_reason = reason
                break
            if show_frame(frame, 'Read the sentence aloud.'):
                capture.fail_reason = 'cancelled'
                break
    except Exception as exc:
        capture.fail_reason, capture.error = 'capture_error', f'{type(exc).__name__}: {exc}'
    finally:
        try:
            recorder.stop()
        except Exception as exc:
            capture.fail_reason, capture.error = 'capture_error', f'{type(exc).__name__}: {exc}'
    capture.audio, capture.audio_t = recorder.samples()
    capture.speech_ms = recorder.speech_ms
    capture.ended_by_silence = recorder.ended_by_silence
    capture.response_start_t, capture.response_end_t = recorder.start_t, recorder.end_t
    if recorder.start_t is not None:
        now_perf, now_wall = clock(), time.time()
        capture.response_start_utc = datetime.fromtimestamp(now_wall + recorder.start_t - now_perf, timezone.utc).isoformat()
        capture.response_end_utc = datetime.fromtimestamp(now_wall + recorder.end_t - now_perf, timezone.utc).isoformat()
        if recorder.start_t < max(issued_t, response_open_t):
            capture.fail_reason = capture.fail_reason or 'response_before_challenge'
    if recorder.error:
        capture.fail_reason, capture.error = capture.fail_reason or 'audio_error', recorder.error
    return capture


def analyze_response(capture: VoiceCapture, *, sentence: Sentence, expected_user: str,
                     gallery: dict[str, Any], engine, config=CONFIG,
                     enrollment=False) -> tuple[C2Result, np.ndarray | None]:
    """Exact words, claimed speaker, aligned lips and uninterrupted face evidence."""
    t0 = time.perf_counter()
    values = dict(sentence_id=sentence.id, sentence=sentence.text, issued_utc=capture.issued_utc,
                  response_start_utc=capture.response_start_utc, response_end_utc=capture.response_end_utc,
                  speech_ms=capture.speech_ms, error=capture.error)
    timings = {}
    def finish(reason='', embedding=None):
        timings['analysis_total'] = (time.perf_counter() - t0) * 1000
        values['timings_ms'] = dict(timings)
        return C2Result(passed=not reason, fail_reason=reason, **values), embedding
    identities = gallery.get('identities') or {}
    centroid = voice_centroid(identities.get(expected_user))
    if not enrollment and centroid is None:
        return finish('no_voice_enrollment')
    if capture.fail_reason:
        return finish(capture.fail_reason)
    if not len(capture.audio) or capture.response_start_t is None or capture.speech_ms == 0:
        return finish('no_speech')
    if capture.response_start_t < capture.issued_t:
        return finish('response_before_challenge')
    if not capture.ended_by_silence:
        return finish('timeout')
    if capture.speech_ms < config.speech_ms_min:
        return finish('no_speech')
    if (len(capture.audio) != len(capture.audio_t) or not np.isfinite(capture.audio).all()
            or not np.isfinite(capture.audio_t).all() or np.any(np.diff(capture.audio_t) <= 0)):
        return finish('audio_error')
    if not capture.faces or len(capture.faces) < config.min_face_frames:
        return finish('face_lost')
    for face in capture.faces:
        reason = face_failure(face, expected_user)
        if reason:
            return finish(reason)
    face_times = np.array([f.t for f in capture.faces])
    if (np.any(np.diff(face_times) <= 0) or np.any(np.diff(face_times) > config.max_frame_gap_s)
            or face_times[0] > capture.response_start_t + config.max_frame_gap_s
            or face_times[-1] < capture.response_end_t - config.max_frame_gap_s):
        return finish('face_lost')
    values['face_ok'] = True
    values['pad_median'] = float(np.median([f.pad_real for f in capture.faces]))
    values['l2_median'] = float(np.median([f.l2 for f in capture.faces]))
    for key in {k for f in capture.faces for k in f.timings_ms}:
        timings[f'{key}_frame_mean'] = float(np.mean([f.timings_ms[key] for f in capture.faces if key in f.timings_ms]))
    # Keep one contiguous speech span, including pauses. Do not splice VAD frames.
    span = ((capture.audio_t >= capture.response_start_t - .10)
            & (capture.audio_t <= capture.response_end_t + .10))
    audio = capture.audio[span]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            asr = pool.submit(engine.transcribe, audio)
            speaker = pool.submit(engine.embedding, audio)
            text, timings['asr'] = asr.result()
            embedding, timings['speaker_features'], timings['speaker_onnx'] = speaker.result()
        values['asr_text'] = text
        values['wer'] = wer(sentence.text, text)
        values['words_ok'] = values['wer'] <= (config.enrollment_wer_max if enrollment else config.challenge_wer_max)
        if not enrollment:
            embedding = unit(embedding)
            values['speaker_score'] = float(embedding @ centroid)
            others = {}
            for user, record in identities.items():
                other = voice_centroid(record)
                if user != expected_user and other is not None:
                    others[user] = float(embedding @ other)
            if others:
                values['speaker_best_other'] = max(others, key=others.get)
                values['speaker_best_other_score'] = max(others.values())
            values['speaker_ok'] = math.isfinite(values['speaker_score']) and values['speaker_score'] >= config.speaker_cosine_min
        t = time.perf_counter()
        lips = lip_score(face_times - capture.audio_t[0], [f.mouth if f.mouth is not None else np.nan for f in capture.faces],
                         capture.audio_t - capture.audio_t[0], capture.audio, max_gap=config.max_frame_gap_s,
                         max_lag_ms=config.max_lip_lag_ms)
        timings['lip_sync'] = (time.perf_counter() - t) * 1000
        values['lipsync_score'], values['lipsync_lag_ms'] = lips['score'], lips['lag_ms']
        values['lipsync_ok'] = lips['score'] is not None and lips['score'] >= config.lip_correlation_min
        if not values['words_ok']:
            return finish('wrong_words')
        if not enrollment and not values['speaker_ok']:
            return finish('wrong_speaker')
        # Voice enrollment quality is face continuity + speech/WER, not lip threshold.
        if not enrollment and not values['lipsync_ok']:
            return finish('no_lip_sync')
        return finish(embedding=unit(embedding))
    except Exception as exc:
        values['error'] = f'{type(exc).__name__}: {exc}'
        return finish('analysis_error')


def collect_voice_enrollment(identity: str, run_utterance: Callable, *, config=CONFIG):
    """Collect >=5 distinct quality sentences; caller saves face+voice atomically."""
    embeddings, quality = [], []
    for index, text in enumerate(ENROLLMENT_SENTENCES, 1):
        for retry in range(config.enrollment_retries + 1):
            result, embedding = run_utterance(Sentence(index, text), enrollment=True)
            quality.append({'sentence_id': index, 'retry': retry, 'speech_ms': result.speech_ms,
                            'wer': result.wer, 'duration_s': result.timings_ms.get('capture', 0) / 1000,
                            'valid': result.passed, 'fail_reason': result.fail_reason})
            if result.passed and embedding is not None:
                embeddings.append(unit(embedding))
                break
            if result.fail_reason in ('cancelled', 'capture_error', 'audio_error', 'tts_unavailable', 'models_unavailable'):
                return None, result.fail_reason
    if len(embeddings) < config.enrollment_min_utterances:
        return None, 'insufficient_voice_enrollment'
    centroid = unit(np.mean(embeddings, axis=0))
    return {'voice_centroid': centroid.tolist(), 'voice_embeddings': [e.tolist() for e in embeddings],
            'voice_valid_utterances': len(embeddings), 'voice_quality': quality,
            'voice_model': 'wespeaker-voxceleb-resnet34', 'voice_threshold_status': config.status}, ''
