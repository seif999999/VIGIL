"""Research C2 voice challenge; thresholds are OPERATING_POINT_NOT_CALIBRATED.

No gallery or attempt-log writes occur here. Opt-in enrollment may export ASR
alignment diagnostics via export_enrollment_asr_debug when the caller supplies
a destination outside protected trees. Lip/RMS correlation is an alignment
heuristic, not proof that the visible face produced the audio.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import secrets
import wave
import threading
import time
import traceback
from typing import Any, Callable, Sequence

import numpy as np

from c2_sentences import CHALLENGES as CHALLENGE_SENTENCES
from c2_sentences import ENROLLMENT as ENROLLMENT_SENTENCES
from c2_sentences import normalize as normalize_text, wer, word_errors
from c2_spike import (
                      Models, RATE, BLOCK, configure_cuda_libraries, lip_score, ort_options, speech_mask, unit)
from facenet_identity import MATCH_THRESHOLD, match_identity
from research_e2e_pad import FROZEN_PAD_SPOOF_MIN, hypoc_real_min

ASSETS = Path(__file__).resolve().parent / 'c2_spike_assets'


@dataclass(frozen=True)
class C2Config:
    status: str = 'OPERATING_POINT_NOT_CALIBRATED'
    challenge_wer_max: float = 0.0
    enrollment_wer_max: float = 0.20
    challenge_max_word_errors: int = 2
    speaker_cosine_min: float = 0.55
    lip_correlation_min: float = 0.35
    speech_ms_min: int = 1500
    max_record_s: float = 8.0
    end_silence_s: float = 0.8
    max_lip_lag_ms: int = 300
    lip_lag_center_ms: int = 0  # search window centre (robot A/V offset); 0 = original
    max_frame_gap_s: float = 1.0  # 12-09: 0.5 aborted robot S3 during robot TTS (Wi-Fi camera stalls)
    min_face_frames: int = 5
    analysis_timeout_s: float = 30.0
    enrollment_min_utterances: int = 3
    enrollment_max_attempts: int = 12  # 2026-11-24 Seif: robot sessions need more tries (was 5)
    enrollment_retries: int = 2


CONFIG = C2Config()

_PROTECTED_DEBUG_DIR_NAMES = frozenset({'attempt_logs', 'data'})


def resolve_enroll_asr_debug_dir(path: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    for part in resolved.parts:
        if part.lower() in _PROTECTED_DEBUG_DIR_NAMES:
            raise ValueError(f'enroll_asr_debug_dir must not write under {part!r}: {resolved}')
    return resolved


def write_mono_pcm16_wav(path: Path, audio: np.ndarray) -> None:
    pcm = np.clip(np.round(audio.astype(np.float64) * 32768.0), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm.tobytes())


def export_enrollment_asr_debug(dest_root: Path, *, attempt_id: str, sentence: Sentence,
                                enrollment_retry: bool, result: C2Result, capture: VoiceCapture,
                                asr_debug: dict | None, model_name: str, device: str) -> None:
    root = resolve_enroll_asr_debug_dir(dest_root)
    attempt_dir = root / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    audio = capture.audio
    has_capture = bool(audio.size) and bool(np.isfinite(audio).all())
    full_name, asr_name = 'full_capture.wav', 'asr_input.wav'
    if has_capture:
        write_mono_pcm16_wav(attempt_dir / full_name, audio)
    dbg = asr_debug or {}
    asr_input = dbg.get('asr_input')
    asr_ran = bool(dbg.get('asr_ran'))
    wrote_asr = False
    if asr_ran and asr_input is not None:
        write_mono_pcm16_wav(attempt_dir / asr_name, asr_input)
        wrote_asr = True
    if not asr_ran:
        actual, wer_value = None, None
    elif not dbg.get('asr_returned'):
        actual, wer_value = None, None
    else:
        actual = dbg.get('asr_text')
        wer_value = dbg.get('wer') if dbg.get('wer') is not None else (
            wer(sentence.text, actual) if actual is not None else None)
    vad_onset = vad_end = None
    if capture.audio_t.size:
        audio_start = float(capture.audio_t[0])
        if capture.response_start_t is not None:
            vad_onset = float(capture.response_start_t - audio_start)
        if capture.response_end_t is not None:
            vad_end = float(capture.response_end_t - audio_start)
    report = {
        'expected_sentence': sentence.text,
        'sentence_id': sentence.id,
        'retry': enrollment_retry,
        'actual_transcript': actual,
        'wer': wer_value,
        'final_result_reason': result.fail_reason or ('ok' if result.passed else ''),
        'error': result.error or None,
        'model': model_name,
        'device': device,
        'rate_hz': RATE,
        'capture_sample_count': int(audio.size),
        'asr_input_sample_count': int(asr_input.size) if asr_input is not None else None,
        'vad_onset_in_capture_s': vad_onset,
        'vad_end_in_capture_s': vad_end,
        'full_capture_wav': full_name if has_capture else None,
        'asr_input_wav': asr_name if wrote_asr else None,
        'asr_slice_start_sample': dbg.get('asr_slice_start_sample'),
        'asr_slice_end_sample': dbg.get('asr_slice_end_sample'),
    }
    (attempt_dir / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@dataclass(frozen=True)
class Sentence:
    id: int
    text: str


_FORCE_SENTENCE_ENV = "VIGIL_C2_FORCE_SENTENCE"


def forced_sentence_id_from_env() -> int | None:
    raw = os.environ.get(_FORCE_SENTENCE_ENV)
    if raw is None or raw == "":
        return None
    try:
        index = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_FORCE_SENTENCE_ENV} must be an integer sentence id 1..{len(CHALLENGE_SENTENCES)} "
            f"(got {raw!r})"
        ) from exc
    if not 1 <= index <= len(CHALLENGE_SENTENCES):
        raise ValueError(
            f"{_FORCE_SENTENCE_ENV} must be an integer sentence id 1..{len(CHALLENGE_SENTENCES)} "
            f"(got {index})"
        )
    return index


def _sentence_from_forced(
    index: int,
    used: set[int],
    *,
    user_id: str | None = None,
    picker: "SentencePicker | None" = None,
) -> Sentence:
    used.add(index)
    if user_id is not None and picker is not None:
        picker._last_by_user[user_id] = index
    return Sentence(index, CHALLENGE_SENTENCES[index - 1])


def pick_b3_challenge_sentence(used: set[int], *, rng=None) -> Sentence:
    """B3: secure random from the pool (session used-set only; no V05 user repeat)."""
    forced = forced_sentence_id_from_env()
    if forced is not None:
        return _sentence_from_forced(forced, used)
    pool = list(range(1, len(CHALLENGE_SENTENCES) + 1))
    candidates = [i for i in pool if i not in used]
    if not candidates:
        used.clear()
        candidates = pool
    index = (rng or secrets.SystemRandom()).choice(candidates)
    used.add(index)
    return Sentence(index, CHALLENGE_SENTENCES[index - 1])


class SentencePicker:
    """Cryptographic choice without repeats in a session or consecutive user sessions."""
    def __init__(self):
        self._last_by_user: dict[str, int] = {}

    def pick(self, user_id: str, used: set[int], *, rng=None) -> Sentence:
        forced = forced_sentence_id_from_env()
        if forced is not None:
            return _sentence_from_forced(forced, used, user_id=user_id, picker=self)
        candidates = [i for i in range(1, len(CHALLENGE_SENTENCES) + 1)
                      if i not in used and i != self._last_by_user.get(user_id)]
        if not candidates:
            # 11-27: pool used up in a long run -> start a new cycle (still no
            # consecutive repeat for this user) instead of failing the attempt.
            used.clear()
            candidates = [i for i in range(1, len(CHALLENGE_SENTENCES) + 1)
                          if i != self._last_by_user.get(user_id)]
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
    pad_backend: str = 'fasnet'


def _observation_error_text(error: Any) -> str:
    if error is None or error is False:
        return ''
    if isinstance(error, str):
        return error
    if isinstance(error, np.ndarray):
        return ' '.join(str(x) for x in error.reshape(-1) if str(x).strip())
    return str(error)


def _observation_identity_str(identity: Any) -> str:
    if identity is None:
        return ''
    if isinstance(identity, str):
        return identity
    if isinstance(identity, np.ndarray):
        flat = identity.reshape(-1)
        if flat.size != 1:
            return ''
        return str(flat[0])
    return str(identity)


def _observation_scalar_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64)
        if arr.size != 1 or not np.isfinite(arr).all():
            return None
        return float(arr.reshape(-1)[0])
    except (TypeError, ValueError):
        return None


def face_failure(
    observation: FaceObservation,
    expected_user: str,
    *,
    match_threshold: float = MATCH_THRESHOLD,
) -> str:
    if observation.face_count > 1:
        return 'multiple_faces'
    if observation.face_count != 1:
        return 'face_lost'
    # 12-09: PAD spoof no longer aborts mid-challenge; it is applied after the voice analysis
    # (see spoof_seen) so recordings keep ASR/speaker/lip evidence. Final result stays DENY.
    required = (observation.t, observation.l2)
    if observation.pad_backend == 'fasnet':
        required += (observation.pad_real, observation.pad_spoof)
    err = _observation_error_text(observation.error)

    def _finite_score(v: Any) -> bool:
        scalar = _observation_scalar_float(v)
        return scalar is not None and math.isfinite(scalar)

    if err or any(not _finite_score(v) for v in required):
        return 'face_evidence_unavailable'
    obs_id = _observation_identity_str(observation.identity)
    l2 = _observation_scalar_float(observation.l2)
    if l2 is None:
        return 'face_evidence_unavailable'
    if not expected_user or obs_id != str(expected_user) or l2 >= float(match_threshold):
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
    pad_backend: str = 'fasnet'
    hypoc_rows: list = field(default_factory=list)
    hypoc_worker: Any = None
    hypoc_scope: Any = None
    hypoc_threshold: float | None = None
    response_open_t: float = 0.0
    plus_first_fail_reason: str = ''
    plus_first_fail_t: float | None = None
    per_frame_face_fail: str = ''
    face_gap_abort: bool = False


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
    word_errors: int | None = None
    pad_backend: str = "fasnet"
    pad_hypoc_median: float | None = None
    pad_hypoc_n: int = 0
    pad_hypoc_threshold: float | None = None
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
C2_LOG_DEFAULTS['c2_mic'] = ''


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
    """Use the runner's actual detector, PAD, identity model and current gallery every frame."""
    def __init__(self, *, engine, detector, fasnet, facenet, gallery, enrollment_index,
                 preprocess='scrfd_align', min_query_embed_norm=2.0,
                 pad_backend='fasnet', hypoc_worker=None, hypoc_rows=None, hypoc_scope=None,
                 hypoc_callback=None, identity_backend='arcface', arcface=None,
                 identity_match_threshold=None):
        self.engine, self.detector, self.fasnet, self.facenet = engine, detector, fasnet, facenet
        self.pad_backend = pad_backend
        self.hypoc_worker, self.hypoc_rows, self.hypoc_scope = hypoc_worker, hypoc_rows, hypoc_scope
        self.hypoc_callback = hypoc_callback
        self.gallery, self.index = gallery, enrollment_index
        self.preprocess, self.min_query_embed_norm = preprocess, min_query_embed_norm
        self.identity_backend = str(identity_backend or "arcface").strip().lower()
        self.arcface = arcface
        from identity_switch import IdentityThresholds, match_identity_backend

        self._id_thresh = IdentityThresholds.for_backend(self.identity_backend)  # type: ignore[arg-type]
        self.identity_match_threshold = (
            float(identity_match_threshold)
            if identity_match_threshold is not None
            else self._id_thresh.match_threshold
        )
        self._match_identity = match_identity_backend

    def __call__(self, frame, captured_t):
        from identity_switch import evaluate_research_identity_evidence_scrfd
        from research_facenet_evidence import (
            evaluate_research_facenet_evidence,
            match_to_low_norm_gallery_is_invalid,
        )
        from research_facenet_diag import nearest_gallery_hit
        t0 = time.perf_counter()
        try:
            det = self.detector.detect(frame)
            timings = {'scrfd': (time.perf_counter() - t0) * 1000}
            if det.face_count != 1 or len(det.faces) < 1:
                return FaceObservation(captured_t, det.face_count, timings_ms=timings)
            face = det.faces[0]
            t = time.perf_counter()
            fas = None
            if self.pad_backend == 'hypoc':
                if getattr(self, 'hypoc_sampling', True) and self.hypoc_worker is not None:
                    row = dict(pad_backend='hypoc', pad_hypoc=None, perf_t=captured_t,
                               pad_hypoc_threshold=getattr(self, 'hypoc_threshold', None))
                    self.hypoc_rows.append(row)
                    self.hypoc_worker.submit(frame, (face.x1, face.y1, face.x2-face.x1, face.y2-face.y1),
                                             captured_t, row, self.hypoc_scope, self.hypoc_callback)
            else:
                fas = self.fasnet.analyze_full_frame(frame, face.bbox)
            timings['pad'] = (time.perf_counter() - t) * 1000
            if fas is not None and _observation_error_text(fas.error):
                return FaceObservation(captured_t, 1, fas.real_score_avg, fas.spoof_score_combined,
                                       error=str(fas.error or ''), timings_ms=timings)
            t = time.perf_counter()
            if self.preprocess == 'scrfd_align':
                evidence = evaluate_research_identity_evidence_scrfd(
                    frame,
                    face.landmarks,
                    backend=self.identity_backend,  # type: ignore[arg-type]
                    facenet_onnx_fwd=getattr(self.facenet, "_onnx_fwd", None),
                    arcface=self.arcface,
                    min_query_embed_norm=self.min_query_embed_norm,
                )
            else:
                from research_facenet_diag import opencv_extract_diag
                x1, y1, x2, y2 = map(int, face.bbox)
                h, w = frame.shape[:2]
                crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                evidence = evaluate_research_facenet_evidence(
                    crop, facenet=self.facenet, opencv_extract_diag_fn=opencv_extract_diag,
                    min_query_embed_norm=self.min_query_embed_norm)
            match = (
                self._match_identity(
                    evidence.embedding,
                    self.gallery,
                    backend=self.identity_backend,  # type: ignore[arg-type]
                    threshold=self.identity_match_threshold,
                    enrollment_index=self.index,
                )
                if evidence.usable_for_match
                else None
            )
            error = str(fas.error or '') if fas is not None else ''
            if match is None:
                error = error or evidence.reason
            else:
                if self.identity_backend == "facenet":
                    hit = nearest_gallery_hit(evidence.embedding, self.index)
                    dirty, reason = match_to_low_norm_gallery_is_invalid(
                        gallery_norm=hit.gallery_norm, distance=match.best_distance
                    )
                    if dirty:
                        error = reason
            timings['face_identity'] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            mouth = self.engine.mouth_from_bbox(frame, face.bbox)
            timings['mouth_landmark'] = (time.perf_counter() - t) * 1000
            return FaceObservation(captured_t, 1,
                                   fas.real_score_avg if fas is not None else None,
                                   fas.spoof_score_combined if fas is not None else None,
                                   match.best_identity_candidate if match else None,
                                   match.best_distance if match else None, mouth, error, timings,
                                   pad_backend=self.pad_backend)
        except Exception as exc:
            return FaceObservation(captured_t, 1, error=f'{type(exc).__name__}: {exc}')
        finally:
            if getattr(self, 'record_details_enabled', False):
                self.record_details = dict(detection=locals().get('det'),
                                          fasnet=locals().get('fas'), identity=locals().get('match'))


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
            if status:
                raise RuntimeError(f'PortAudio input status: {status}')
            if count != BLOCK:
                raise RuntimeError(f'Expected {BLOCK} audio frames, got {count}')
            adc_time = float(ti.inputBufferAdcTime)
            if not math.isfinite(adc_time) or adc_time <= 0:
                raise RuntimeError(f'Microphone {self.mic} returned invalid ADC timestamp {adc_time}; '
                                   'select an input with valid callback timestamps')
            observed = adc_time + self.offset
            stamp = observed
            if self.chunks:
                block_seconds = BLOCK / RATE
                delta = observed - self.chunks[-1][0]
                if abs(delta - block_seconds) > .015:
                    raise RuntimeError(f'audio_clock_gap: mic={self.mic} '
                                       f'observed={delta * 1000:.1f} ms expected={block_seconds * 1000:.1f} ms')
                # Use the first hardware timestamp and exact PCM sample count
                # for the response timeline; independently validate later ADC
                # timestamps so jitter cannot accumulate into clock drift.
                stamp = self.chunks[0][0] + len(self.chunks) * block_seconds
                drift = observed - stamp
                if abs(drift) > .015:
                    raise RuntimeError(f'audio_clock_drift: mic={self.mic} '
                                       f'offset={drift * 1000:.1f} ms')
            self.chunks.append((observed, data.copy().reshape(-1)))
            if self.vad.is_speech(data.tobytes(), RATE):
                if self.start_t is None:
                    self.start_t = stamp
                self.end_t = stamp + count / RATE
                self.speech_ms += 30
                self.silence_ms = 0
            elif self.start_t is not None:
                self.silence_ms += 30
            if self.start_t is not None and self.silence_ms >= self.config.end_silence_s * 1000:
                min_run = getattr(self, 'min_speech_run_ms', 0) or 0
                if min_run > 0 and self.speech_ms < min_run:
                    self.start_t = self.end_t = None
                    self.speech_ms = self.silence_ms = 0
                else:
                    self.ended_by_silence = True
                    self.done.set()
            elif len(self.chunks) * BLOCK / RATE >= self.config.max_record_s:
                self.done.set()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.done.set()

    def start(self):
        settings = dict(samplerate=RATE, channels=1, dtype='int16', device=self.mic)
        if self.stream_factory is None:
            import sounddevice as sd
            device = sd.query_devices(self.mic, kind='input')
            host_api = sd.query_hostapis(device['hostapi'])
            if host_api['name'] == 'Windows WASAPI':
                # Shared-mode conversion lets the device run at its native rate
                # while the recorder receives timed 16 kHz PCM16 blocks.
                settings['extra_settings'] = sd.WasapiSettings(auto_convert=True)
            sd.check_input_settings(**settings)
            factory = sd.InputStream
        else:
            factory = self.stream_factory
        self.stream = factory(blocksize=BLOCK, callback=self._callback, **settings)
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
        times = self.chunks[0][0] + np.arange(audio.size, dtype=np.float64) / RATE
        return audio, times


def _format_capture_error(exc: BaseException) -> str:
    lines = traceback.format_exc().strip().splitlines()
    last = lines[-1].strip() if lines else ''
    text = f'{type(exc).__name__}: {exc}'
    return f'{text} | {last}' if last else text


def capture_response(*, read_frame, observe_frame, show_frame, expected_user,
                     issued_t, issued_utc, response_open_t, mic=None, stop_check=lambda: False,
                     config=CONFIG, recorder_factory=AudioRecorder, clock=time.perf_counter,
                     wait_for_audio_ready=False, shadow_capture: bool = False,
                     identity_match_threshold: float = MATCH_THRESHOLD):
    """Consume only fresh frames; check every consumed frame while recording.

    Caller must show the sentence, finish TTS, then invoke this function.
    read_frame returns (ok, frame, token, host_capture_t), never buffered copies.
    """
    capture = VoiceCapture(issued_t=issued_t, issued_utc=issued_utc, response_open_t=response_open_t)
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
                    capture.face_gap_abort = True
                    if shadow_capture:
                        if not capture.plus_first_fail_reason:
                            capture.plus_first_fail_reason = 'face_lost'
                            capture.plus_first_fail_t = clock()
                    else:
                        capture.fail_reason = 'face_lost'
                        break
                time.sleep(.005)
                continue
            if captured_t < response_open_t:
                continue
            last_token, last_frame_t = token, captured_t
            observation = observe_frame(frame, captured_t)
            capture.faces.append(observation)
            reason = face_failure(
                observation, expected_user, match_threshold=identity_match_threshold
            )
            if reason:
                capture.per_frame_face_fail = reason
                capture.fail_reason = reason
                break
            if wait_for_audio_ready:
                message = ('Speak now' if len(recorder.chunks) > 0 and not recorder.done.is_set()
                           else 'Preparing microphone...')
            else:
                message = 'Read the sentence aloud.'
            if not recorder.done.is_set() and show_frame(frame, message):
                capture.fail_reason = 'cancelled'
                break
    except Exception as exc:
        capture.fail_reason, capture.error = 'capture_error', _format_capture_error(exc)
    finally:
        try:
            recorder.stop()
        except Exception as exc:
            capture.fail_reason, capture.error = 'capture_error', _format_capture_error(exc)
    try:
        capture.audio, capture.audio_t = recorder.samples()
        capture.speech_ms = recorder.speech_ms
        capture.ended_by_silence = recorder.ended_by_silence
        capture.response_start_t, capture.response_end_t = recorder.start_t, recorder.end_t
        start_t = recorder.start_t
        end_t = recorder.end_t
        if start_t is not None:
            start_t_f = float(start_t)
            end_t_f = float(end_t) if end_t is not None else start_t_f
            now_perf, now_wall = clock(), time.time()
            capture.response_start_utc = datetime.fromtimestamp(
                now_wall + start_t_f - now_perf, timezone.utc).isoformat()
            capture.response_end_utc = datetime.fromtimestamp(
                now_wall + end_t_f - now_perf, timezone.utc).isoformat()
            if start_t_f < max(issued_t, response_open_t):
                if shadow_capture:
                    if not capture.plus_first_fail_reason:
                        capture.plus_first_fail_reason = 'response_before_challenge'
                        capture.plus_first_fail_t = start_t_f
                else:
                    capture.fail_reason = capture.fail_reason or 'response_before_challenge'
        rec_err = _observation_error_text(getattr(recorder, 'error', ''))
        if rec_err:
            capture.fail_reason, capture.error = capture.fail_reason or 'audio_error', rec_err
    except Exception as exc:
        capture.fail_reason, capture.error = 'capture_error', _format_capture_error(exc)
    return capture


def analyze_response(capture: VoiceCapture, *, sentence: Sentence, expected_user: str,
                     gallery: dict[str, Any], engine, config=CONFIG,
                     enrollment=False, asr_debug_collector: dict | None = None,
                     rules_mode: str = "plus",
                     identity_match_threshold: float = MATCH_THRESHOLD,
                     disabled_rules: frozenset[str] | None = None) -> tuple[C2Result, np.ndarray | None]:
    """Exact words, claimed speaker, aligned lips and uninterrupted face evidence."""
    t0 = time.perf_counter()
    values = dict(pad_backend=capture.pad_backend,
                  sentence_id=sentence.id, sentence=sentence.text, issued_utc=capture.issued_utc,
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
    from research_rule_sets import RTCAPTCHA_SPEECH_ONSET_MAX_S

    open_t = float(capture.response_open_t or 0.0)
    # 12-11 review: rtCaptcha onset rule is for authentication only, never enrollment.
    if not enrollment and open_t > 0 and capture.response_start_t - open_t > RTCAPTCHA_SPEECH_ONSET_MAX_S:
        return finish('late_response_onset')
    from research_thesis_rules import (
        RULE_T009,
        RULE_T170,
        RULE_T171,
        plus_max_word_errors,
        rule_enabled,
    )

    disabled = disabled_rules if disabled_rules is not None else frozenset()
    plus_rules = rules_mode != "baseline"
    if plus_rules and rule_enabled(RULE_T170, disabled) and capture.response_start_t < capture.issued_t:
        return finish('response_before_challenge')
    if not capture.ended_by_silence:
        return finish('timeout')
    if plus_rules and rule_enabled(RULE_T171, disabled) and capture.speech_ms < config.speech_ms_min:
        return finish('no_speech')
    if len(capture.audio) != len(capture.audio_t):
        values['error'] = 'Audio sample and timestamp counts differ'
        return finish('audio_error')
    if not np.isfinite(capture.audio).all() or not np.isfinite(capture.audio_t).all():
        values['error'] = 'Audio samples or timestamps are not finite'
        return finish('audio_error')
    steps = np.diff(capture.audio_t)
    if np.any(steps <= 0):
        values['error'] = f'Audio timestamps not strictly increasing: minimum step={steps.min() * 1000:.3f} ms'
        return finish('audio_error')
    if not capture.faces or len(capture.faces) < config.min_face_frames:
        return finish('face_lost')
    for face in capture.faces:
        reason = face_failure(
            face, expected_user, match_threshold=identity_match_threshold
        )
        if reason:
            return finish(reason)
    face_times = np.array([f.t for f in capture.faces])
    if plus_rules and (
        np.any(np.diff(face_times) <= 0)
        or np.any(np.diff(face_times) > config.max_frame_gap_s)
        or face_times[0] > capture.response_start_t + config.max_frame_gap_s
        or face_times[-1] < capture.response_end_t - config.max_frame_gap_s
    ):
        return finish('face_lost')
    values['face_ok'] = True
    values['pad_backend'] = capture.pad_backend
    if capture.pad_backend == 'fasnet':
        values['pad_median'] = float(np.median([f.pad_real for f in capture.faces]))
    values['l2_median'] = float(np.median([f.l2 for f in capture.faces]))
    for key in {k for f in capture.faces for k in f.timings_ms}:
        timings[f'{key}_frame_mean'] = float(np.mean([f.timings_ms[key] for f in capture.faces if key in f.timings_ms]))
    # Keep one contiguous speech span, including pauses. Do not splice VAD frames.
    speaker_pad_s = .10
    asr_pad_s = .30 if enrollment else speaker_pad_s
    speaker_span = ((capture.audio_t >= capture.response_start_t - speaker_pad_s)
                    & (capture.audio_t <= capture.response_end_t + speaker_pad_s))
    asr_span = ((capture.audio_t >= capture.response_start_t - asr_pad_s)
                & (capture.audio_t <= capture.response_end_t + asr_pad_s))
    speaker_audio = capture.audio[speaker_span]
    asr_audio = capture.audio[asr_span]
    if enrollment:
        timings['asr_pad_s'] = asr_pad_s
        timings['speaker_pad_s'] = speaker_pad_s
        timings['capture_duration_s'] = float(len(capture.audio) / RATE)
        timings['asr_input_duration_s'] = float(len(asr_audio) / RATE)
        audio_start_t = float(capture.audio_t[0])
        timings['speech_onset_in_capture_s'] = float(capture.response_start_t - audio_start_t)
        timings['speech_end_in_capture_s'] = float(capture.response_end_t - audio_start_t)
        timings['capture_rms'] = float(np.sqrt(np.mean(capture.audio ** 2)))
        timings['capture_peak'] = float(np.max(np.abs(capture.audio)))
        if asr_audio.size:
            timings['asr_input_rms'] = float(np.sqrt(np.mean(asr_audio ** 2)))
            timings['asr_input_peak'] = float(np.max(np.abs(asr_audio)))
    asr_debug = asr_debug_collector if enrollment else None

    def run_asr():
        idx = np.flatnonzero(asr_span)
        if idx.size:
            slice_start, slice_end = int(idx[0]), int(idx[-1]) + 1
        else:
            slice_start, slice_end = None, None
        asr_debug.update(asr_ran=True, asr_input=asr_audio,
                         asr_slice_start_sample=slice_start,
                         asr_slice_end_sample=slice_end)
        text, asr_ms = engine.transcribe(asr_audio)
        asr_debug.update(asr_returned=True, asr_text=text)
        return text, asr_ms

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            asr = (pool.submit(run_asr) if asr_debug is not None
                   else pool.submit(engine.transcribe, asr_audio))
            speaker = pool.submit(engine.embedding, speaker_audio)
            text, timings['asr'] = asr.result()
            embedding, timings['speaker_features'], timings['speaker_onnx'] = speaker.result()
        values['asr_text'] = text
        values['wer'] = wer(sentence.text, text)
        if asr_debug is not None:
            asr_debug['wer'] = values['wer']
        values['word_errors'] = word_errors(sentence.text, text)
        if enrollment:
            values['words_ok'] = values['wer'] <= config.enrollment_wer_max
        elif rules_mode == "baseline":
            values['words_ok'] = values['word_errors'] == 0
        else:
            values['words_ok'] = values['word_errors'] <= plus_max_word_errors(disabled)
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
                         max_lag_ms=config.max_lip_lag_ms,
                         lag_center_ms=config.lip_lag_center_ms)
        timings['lip_sync'] = (time.perf_counter() - t) * 1000
        values['lipsync_score'], values['lipsync_lag_ms'] = lips['score'], lips['lag_ms']
        values['lipsync_ok'] = lips['score'] is not None and lips['score'] >= config.lip_correlation_min
        if capture.pad_backend == 'hypoc':
            if capture.hypoc_worker is not None:
                capture.hypoc_worker.finish(capture.hypoc_scope)
            scores = [r['pad_hypoc'] for r in capture.hypoc_rows
                      if r.get('pad_hypoc') is not None and math.isfinite(r['pad_hypoc'])]
            threshold = capture.hypoc_threshold if capture.hypoc_threshold is not None else hypoc_real_min()
            values['pad_hypoc_n'] = len(scores)
            values['pad_hypoc_median'] = float(np.median(scores)) if scores else None
            values['pad_hypoc_threshold'] = threshold
            if enrollment:
                print(f"[ENROLL VOICE] c2_pad_hypoc_n={len(scores)} "
                      f"median={values['pad_hypoc_median']} threshold={threshold}", flush=True)
            if (
                rule_enabled(RULE_T009, disabled)
                and len(scores) >= 3
                and values['pad_hypoc_median'] < threshold
            ):
                return finish('pad_spoof')
        elif (
            rule_enabled(RULE_T009, disabled)
            and any(
                f.pad_spoof is not None and math.isfinite(f.pad_spoof) and f.pad_spoof >= FROZEN_PAD_SPOOF_MIN
                for f in capture.faces
            )
        ):
            return finish('pad_spoof')  # deferred PAD veto: evidence above is already in values
        if not values['words_ok']:
            if enrollment:
                print(f"[ENROLL VOICE] wrong_words expected={sentence.text!r} "
                      f"actual={text!r} wer={values['wer']:.3f} "
                      f"capture_duration_s={timings.get('capture_duration_s', 0):.3f} "
                      f"asr_input_duration_s={timings.get('asr_input_duration_s', 0):.3f} "
                      f"speech_onset_in_capture_s={timings.get('speech_onset_in_capture_s', 0):.3f} "
                      f"speech_end_in_capture_s={timings.get('speech_end_in_capture_s', 0):.3f} "
                      f"capture_rms={timings.get('capture_rms', 0):.4f} "
                      f"capture_peak={timings.get('capture_peak', 0):.4f} "
                      f"asr_input_rms={timings.get('asr_input_rms', 0):.4f} "
                      f"asr_input_peak={timings.get('asr_input_peak', 0):.4f}",
                      flush=True)
                return finish('wrong_words')
            if rules_mode == "baseline":
                return finish('b3_transcript_mismatch')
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


VOICE_TOO_QUIET_PHRASE = 'I could not hear you clearly. Please speak louder.'


def collect_voice_enrollment(identity: str, run_utterance: Callable, *, config=CONFIG,
                             show_feedback: Callable[..., bool] | None = None,
                             speak_feedback: Callable[[str], None] | None = None):
    """Collect distinct quality sentences up to enrollment_min_utterances; caller saves face+voice atomically."""
    embeddings, quality = [], []
    target = config.enrollment_min_utterances
    total_attempts = 0
    for index, text in enumerate(ENROLLMENT_SENTENCES, 1):
        if len(embeddings) >= target or total_attempts >= config.enrollment_max_attempts:
            break
        sentence = Sentence(index, text)
        for retry in range(config.enrollment_retries + 1):
            if total_attempts >= config.enrollment_max_attempts:
                break
            total_attempts += 1
            progress = (len(embeddings) + 1, target)
            result, embedding = run_utterance(sentence, enrollment=True,
                                              enrollment_retry=retry > 0,
                                              enrollment_progress=progress)
            accepted = result.passed and embedding is not None
            accepted_count = len(embeddings) + (1 if accepted else 0)
            print(f"[ENROLL VOICE] sentence={index}/{len(ENROLLMENT_SENTENCES)} "
                  f"attempt={total_attempts}/{config.enrollment_max_attempts} "
                  f"accepted={accepted_count}/{target} "
                  f"outcome={'PASS' if accepted else 'FAIL'} "
                  f"reason={result.fail_reason or ('ok' if accepted else 'missing_embedding')} "
                  f"speech_ms={result.speech_ms} wer={result.wer} error={result.error or '-'}",
                  flush=True)
            quality.append({'sentence_id': index, 'retry': retry, 'speech_ms': result.speech_ms,
                            'wer': result.wer, 'duration_s': result.timings_ms.get('capture', 0) / 1000,
                            'valid': accepted, 'fail_reason': result.fail_reason})
            if accepted:
                embeddings.append(unit(embedding))
                break
            if result.fail_reason in ('cancelled', 'capture_error', 'audio_error', 'tts_unavailable', 'models_unavailable'):
                detail = f": {result.error}" if result.error else ""
                if show_feedback is not None and result.fail_reason != 'cancelled':
                    show_feedback(None, 'Voice enrollment could not finish.')
                return None, result.fail_reason + detail
            at_global_cap = total_attempts >= config.enrollment_max_attempts
            if result.fail_reason == 'no_speech' and speak_feedback is not None and not at_global_cap:
                try:
                    speak_feedback(VOICE_TOO_QUIET_PHRASE)
                except Exception:
                    pass
            if show_feedback is not None and not at_global_cap:
                if retry < config.enrollment_retries:
                    message = {
                        'no_speech': 'Too quiet. Speak louder and try again.',
                        'wrong_words': 'Words did not match. Try again.',
                        'timeout': 'Time ran out. Try this sentence again.',
                        'face_lost': 'Keep your face in view. Try again.',
                        'multiple_faces': 'One person only. Try again.',
                    }.get(result.fail_reason, 'Please try this sentence again.')
                else:
                    message = f'Sentence skipped after {retry + 1} attempts.'
                if show_feedback(sentence, message, enrollment_progress=progress):
                    return None, 'cancelled'
    if len(embeddings) < target:
        if show_feedback is not None:
            show_feedback(None, f'Voice enrollment failed: {len(embeddings)}/{target} needed.')
        return None, 'insufficient_voice_enrollment'
    centroid = unit(np.mean(embeddings, axis=0))
    return {'voice_centroid': centroid.tolist(), 'voice_embeddings': [e.tolist() for e in embeddings],
            'voice_valid_utterances': len(embeddings), 'voice_quality': quality,
            'voice_model': 'wespeaker-voxceleb-resnet34', 'voice_threshold_status': config.status}, ''
