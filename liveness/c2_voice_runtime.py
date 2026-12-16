"""Blocking C2 interaction using the existing camera and laptop speech engine."""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
import secrets
import time

import cv2
import numpy as np

from c2_voice import (CONFIG, AudioRecorder, C2Result, FaceObservation, FaceVerifier, VoiceEngine, analyze_response,
                      _observation_error_text, _observation_identity_str, capture_response,
                      export_enrollment_asr_debug, face_failure, utc_now, voice_centroid)
from challenge1_tts import (laptop_speech_idle, laptop_tts_engine_name,
                            purge_laptop_speech, speak_laptop_only)
from research_e2e_hud import draw_c2_prompt
from research_e2e_perf import unpack_camera_read

C2_READ_INSTRUCTION = (
    "Find the sentence on the left side of the screen. When Speak now appears on the screen, read it out loud."
)
ENROLLMENT_TTS_RETRY = (
    "Find the sentence on the left side of the screen. When Speak now appears on the screen, repeat it out loud."
)

_ENROLL_WAIT_S = 0.02


def _format_identity_mismatch_diagnostic(*, stage: str, expected_user: str,
                                        observation: FaceObservation | None) -> str:
    observed_identity = '?'
    observed_l2 = ''
    if observation is not None:
        observed = _observation_identity_str(observation.identity)
        if observed:
            observed_identity = observed
        if observation.l2 is not None:
            observed_l2 = f'{observation.l2:.4g}'
    parts = [f'stage={stage}', f'expected={expected_user}', f'observed={observed_identity}']
    if observed_l2:
        parts.append(f'observed_l2={observed_l2}')
    return '; '.join(parts)


def _identity_mismatch_result_error(*, stage: str, expected_user: str,
                                    observation: FaceObservation | None,
                                    prior_error: str = '', seen_l2=None) -> str:
    diagnostic = _format_identity_mismatch_diagnostic(
        stage=stage, expected_user=expected_user, observation=observation)
    vals = [float(v) for v in (seen_l2 or []) if v is not None and np.isfinite(v)]
    if vals:
        diagnostic += (f'; frames={len(vals)} l2_min={min(vals):.2f} '
                       f'l2_median={float(np.median(vals)):.2f} l2_max={max(vals):.2f} '
                       f'over9={sum(v >= 9.0 for v in vals)}')
    if prior_error:
        return f'{prior_error}; {diagnostic}'
    return diagnostic


def show_enrollment_feedback(sentence, message, *, cap, window, poll_key, stop_check,
                             enrollment_progress=None):
    deadline = time.perf_counter() + 1.5
    while time.perf_counter() < deadline:
        if stop_check():
            return True
        ok, frame, _ = unpack_camera_read(cap.read())
        display = frame.copy() if ok and frame is not None else np.zeros((480, 640, 3), np.uint8)
        draw_c2_prompt(display, sentence=sentence.text if sentence else '', message=message,
                       enrollment=True, enrollment_progress=enrollment_progress)
        cv2.imshow(window, display)
        if poll_key(20) & 255 in (27, ord('q'), ord('Q'), ord('r'), ord('R')):
            return True
    return False


class C2VoiceRuntime:
    def __init__(self, *, assets, device='auto', model_name='small.en', mic=None,
                 speak=True, engine_factory=VoiceEngine, config=CONFIG,
                 enroll_asr_debug_dir: Path | None = None, instruction_speaker=None):
        # instruction_speaker(text) must block until speech has finished (robot voice).
        self.instruction_speaker = instruction_speaker
        self.instruction_purger = None  # stops in-flight robot speech on abort
        self.recorder_factory = AudioRecorder  # RobotMicRecorder factory for --c2-mic robot
        self.assets, self.device, self.model_name = assets, device, model_name
        self.mic, self.speak, self.config = mic, speak, config
        self.engine_factory = engine_factory
        self.enroll_asr_debug_dir = enroll_asr_debug_dir
        self._engine = None
        self.pad_backend = "fasnet"
        self.hypoc_worker = None
        self.hypoc_threshold = None
        self.audio_injection = None  # opt-in; enrollment always uses its normal recorder
        self._last_dual_verdict = None

    def _export_enroll_asr_debug(self, *, sentence, enrollment_retry, capture, result, asr_debug):
        if not self.enroll_asr_debug_dir:
            return
        try:
            export_enrollment_asr_debug(
                self.enroll_asr_debug_dir,
                attempt_id=secrets.token_hex(8),
                sentence=sentence,
                enrollment_retry=enrollment_retry,
                result=result,
                capture=capture,
                asr_debug=asr_debug,
                model_name=self.model_name,
                device=self.device,
            )
        except Exception as exc:
            print(f"[ENROLL ASR DEBUG] warning: export failed ({type(exc).__name__}: {exc})", flush=True)

    def engine(self):
        if self._engine is None:
            engine = self.engine_factory(self.assets, device=self.device, model_name=self.model_name)
            engine.mouth_from_bbox(np.full((192, 192, 3), 127, np.uint8), (16, 16, 176, 176))
            engine.transcribe(np.zeros(8000, np.float32))
            self._engine = engine
        return self._engine

    def run_utterance(self, sentence, *, expected_user, gallery, enrollment_index,
                      cap, window, detector, fasnet, facenet, poll_key,
                      stop_check, preprocess='scrfd_align', min_query_embed_norm=2.0,
                      enrollment=False, enrollment_retry=False, enrollment_progress=None,
                      record_observer=None, rule_set=None,
                      identity_backend='arcface', arcface=None,
                      identity_match_threshold=None):
        self._last_dual_verdict = None
        total_start = time.perf_counter()
        common = dict(sentence_id=sentence.id, sentence=sentence.text,
                      pad_backend=self.pad_backend,
                      pad_hypoc_threshold=self.hypoc_threshold)
        injected_recorder = None
        injection = self.audio_injection if not enrollment else None
        if injection is not None:
            from c2_audio_injection import FileAudioRecorder, load_audio
            path = injection.select(sentence.id)
            if path is None:
                return C2Result(fail_reason='inject_audio_missing', **common), None
            try:
                injected_recorder = FileAudioRecorder(load_audio(path), config=self.config)
            except Exception as exc:
                return C2Result(fail_reason='capture_error', error=f'{type(exc).__name__}: {exc}', **common), None
        if not enrollment and voice_centroid((gallery.get('identities') or {}).get(expected_user)) is None:
            return C2Result(fail_reason='no_voice_enrollment', **common), None
        if stop_check():
            return C2Result(fail_reason='cancelled', **common), None

        sequence, last_token = 0, None
        latest_preview = np.zeros((480, 640, 3), np.uint8)
        status_phase = ['']
        abort_latched = False

        def local_stop_check() -> bool:
            return stop_check() or abort_latched

        def _latch_abort_key(key: int) -> None:
            nonlocal abort_latched
            if key in (27, ord('q'), ord('Q'), ord('r'), ord('R')):
                abort_latched = True

        def read_frame():
            nonlocal sequence, latest_preview
            ok, image, token = unpack_camera_read(cap.read())
            if not token:
                sequence += 1
                token = sequence
            if ok and image is not None:
                latest_preview = image.copy()
            return ok, image, token, time.perf_counter()

        def _present_preview(*, show_sentence: bool = True, message: str | None = None) -> int:
            display = latest_preview.copy()
            draw_c2_prompt(
                display,
                sentence=sentence.text if show_sentence and sentence else '',
                message=status_phase[0] if message is None else message,
                enrollment=enrollment,
                enrollment_progress=enrollment_progress if enrollment else None,
            )
            cv2.imshow(window, display)
            key = poll_key(1) & 255
            _latch_abort_key(key)
            return key

        def show_frame(image, phase):
            status_phase[0] = phase
            key = _present_preview(message=phase)
            return abort_latched or key in (27, ord('q'), ord('Q'), ord('r'), ord('R')) or stop_check()

        def display_only_draw(*, show_sentence: bool = True) -> bool:
            nonlocal latest_preview
            if stop_check():
                return True
            ok, image, _ = unpack_camera_read(cap.read())
            if ok and image is not None:
                latest_preview = image.copy()
            _present_preview(show_sentence=show_sentence)
            return local_stop_check()

        def _wait_enroll_future(future) -> None:
            """Keep preview responsive until an enrollment worker future finishes."""
            while not future.done():
                wait((future,), timeout=_ENROLL_WAIT_S)
                display_only_draw()

        utterance_executor: ThreadPoolExecutor | None = None

        def _shutdown_utterance_executor() -> None:
            nonlocal utterance_executor
            if utterance_executor is not None:
                utterance_executor.shutdown(wait=True, cancel_futures=True)
                utterance_executor = None

        utterance_executor = ThreadPoolExecutor(max_workers=1)
        try:
            if enrollment or self._engine is None:
                status_phase[0] = ('Preparing voice enrollment...' if enrollment
                                   else 'Preparing voice check...')
                load_cancelled = False
                load_future = utterance_executor.submit(self.engine)
                while not load_future.done():
                    if local_stop_check():
                        load_cancelled = True
                    wait((load_future,), timeout=_ENROLL_WAIT_S)
                    display_only_draw(show_sentence=enrollment)
                    if local_stop_check():
                        load_cancelled = True
                try:
                    engine = load_future.result()
                except Exception as exc:
                    self._engine = None
                    return C2Result(fail_reason='models_unavailable',
                                    error=f'{type(exc).__name__}: {exc}', **common), None
                if load_cancelled or local_stop_check():
                    return C2Result(fail_reason='cancelled', **common), None
            else:
                engine = self.engine()

            hypoc_rows, hypoc_scope = [], object()
            backend = self.pad_backend
            verifier = FaceVerifier(
                engine=engine,
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                gallery=gallery,
                enrollment_index=enrollment_index,
                preprocess=preprocess,
                min_query_embed_norm=min_query_embed_norm,
                pad_backend=backend,
                hypoc_worker=self.hypoc_worker,
                hypoc_rows=hypoc_rows,
                hypoc_scope=hypoc_scope,
                identity_backend=identity_backend,
                arcface=arcface,
                identity_match_threshold=identity_match_threshold,
            )
            id_match_thr = verifier.identity_match_threshold
            verifier.hypoc_sampling = False
            verifier.hypoc_threshold = self.hypoc_threshold
            if record_observer is not None:
                verifier.record_details_enabled = True

            seen_l2 = []  # per-frame identity L2 for mismatch diagnostics

            def serialized_verifier(frame, captured_t):
                if record_observer is not None:
                    from research_recording import observer_call
                    record_binding = observer_call(record_observer, 'binding')
                if backend == 'hypoc' and record_observer is not None:
                    verifier.hypoc_callback = lambda row, binding=record_binding: observer_call(
                        record_observer, 'hypoc_score', row, binding)
                future = utterance_executor.submit(verifier, frame, captured_t)
                verifier_cancelled = False
                while not future.done():
                    if local_stop_check():
                        verifier_cancelled = True
                    wait((future,), timeout=_ENROLL_WAIT_S)
                    display_only_draw()
                    if local_stop_check():
                        verifier_cancelled = True
                try:
                    observation = future.result()
                except Exception as exc:
                    return FaceObservation(captured_t, 0, error=f'{type(exc).__name__}')
                if record_observer is not None:
                    observer_call(record_observer, 'models', getattr(verifier, 'record_details', None),
                                  record_binding, captured_t)
                if verifier_cancelled:
                    return FaceObservation(captured_t, 0, error='cancelled')
                seen_l2.append(observation.l2)
                return observation

            observe_frame = serialized_verifier
            face_check = serialized_verifier

            ok, frame, _, _ = read_frame()
            if not ok or frame is None:
                return C2Result(fail_reason='face_lost', **common), None
            prompt = 'Wait for the speaking cue.' if enrollment else 'Wait for Speak now.'
            if show_frame(frame, prompt):
                return C2Result(fail_reason='cancelled', **common), None
            issued_t, issued_utc = time.perf_counter(), utc_now()
            if record_observer is not None:
                from research_recording import observer_call
                observer_call(record_observer, 'event', 'c2_issued', sentence_id=sentence.id,
                              utc=issued_utc, perf_t=issued_t)
            if injected_recorder is not None:
                injected_recorder.begin(issued_t)
                if record_observer is not None:
                    observer_call(record_observer, 'event', 'c2_audio_input',
                                  input_source=injection.input_source, perf_t=issued_t)
            common['issued_utc'] = issued_utc
            tts_start = time.perf_counter()
            if self.speak:
                tts_executor = ThreadPoolExecutor(max_workers=1)
                tts_future = None
                try:
                    purge_laptop_speech()
                    robot_speaker = self.instruction_speaker
                    if robot_speaker is None and laptop_tts_engine_name() in ('none', 'pending'):
                        return C2Result(fail_reason='tts_unavailable', **common), None
                    spoken = ENROLLMENT_TTS_RETRY if enrollment and enrollment_retry else C2_READ_INSTRUCTION
                    if robot_speaker is not None:
                        tts_future = tts_executor.submit(robot_speaker, spoken)
                    else:
                        tts_future = tts_executor.submit(speak_laptop_only, spoken, blocking=True)
                    tts_last_frame, tts_last_token = time.perf_counter(), None
                    while not tts_future.done():
                        if local_stop_check() or time.perf_counter() - tts_start > 30:
                            purge_laptop_speech()
                            return C2Result(fail_reason='cancelled' if local_stop_check() else 'tts_unavailable', **common), None
                        ok, image, token, stamp = read_frame()
                        if ok and image is not None and token != tts_last_token:
                            tts_last_token, tts_last_frame = token, stamp
                            observation = face_check(image, stamp)
                            if local_stop_check():
                                purge_laptop_speech()
                                return C2Result(fail_reason='cancelled', **common), None
                            reason = face_failure(observation, expected_user)
                            if reason or show_frame(image, prompt):
                                purge_laptop_speech()
                                if reason == 'identity_mismatch':
                                    error = _identity_mismatch_result_error(
                                        stage='instructions', expected_user=expected_user,
                                        observation=observation, seen_l2=seen_l2)
                                    return C2Result(fail_reason=reason, error=error, **common), None
                                return C2Result(fail_reason=reason or 'cancelled', **common), None
                        elif time.perf_counter() - tts_last_frame > self.config.max_frame_gap_s:
                            purge_laptop_speech()
                            return C2Result(fail_reason='face_lost', **common), None
                        if enrollment:
                            if display_only_draw():
                                purge_laptop_speech()
                                return C2Result(fail_reason='cancelled', **common), None
                        else:
                            time.sleep(.005)
                    tts_future.result()
                    if robot_speaker is None and not laptop_speech_idle():
                        return C2Result(fail_reason='tts_unavailable', error='laptop_tts_not_finished', **common), None
                except Exception as exc:
                    return C2Result(fail_reason='tts_unavailable', error=f'{type(exc).__name__}: {exc}', **common), None
                finally:
                    # Aborted mid-instruction: stop robot speech so it cannot overlap the next attempt.
                    if (tts_future is not None and not tts_future.done()
                            and self.instruction_purger is not None):
                        try:
                            self.instruction_purger()
                        except Exception:
                            pass
                    tts_executor.shutdown(wait=False, cancel_futures=True)
            tts_ms = (time.perf_counter() - tts_start) * 1000
            if local_stop_check():
                return C2Result(fail_reason='cancelled', **common), None
            ok, frame, barrier, _ = read_frame()
            last_token = barrier
            if not ok or frame is None:
                return C2Result(fail_reason='face_lost', **common), None
            message = 'Preparing microphone...'
            if show_frame(frame, message):
                return C2Result(fail_reason='cancelled', **common), None
            response_open_t = issued_t if injected_recorder is not None else time.perf_counter()

            def fresh_frame():
                nonlocal last_token
                ok, image, token, stamp = read_frame()
                if token == last_token:
                    return False, None, token, stamp
                last_token = token
                return ok, image, token, stamp

            rs = rule_set
            lenient_plus_capture = bool(
                rs is not None and (rs.shadow or rs.rules == "baseline")
            )
            capture_t = time.perf_counter()
            verifier.hypoc_sampling = True
            capture = capture_response(
                read_frame=fresh_frame,
                observe_frame=observe_frame,
                show_frame=show_frame,
                expected_user=expected_user,
                issued_t=issued_t,
                issued_utc=issued_utc,
                response_open_t=response_open_t,
                mic=self.mic,
                recorder_factory=(lambda **kw: injected_recorder) if injected_recorder is not None else self.recorder_factory,
                stop_check=local_stop_check,
                config=self.config,
                wait_for_audio_ready=True,
                shadow_capture=lenient_plus_capture,
                identity_match_threshold=id_match_thr,
            )
            verifier.hypoc_sampling = False
            capture.pad_backend = backend
            capture.hypoc_rows, capture.hypoc_scope = hypoc_rows, hypoc_scope
            capture.hypoc_worker = self.hypoc_worker if backend == 'hypoc' else None
            capture.hypoc_threshold = self.hypoc_threshold
            capture_ms = (time.perf_counter() - capture_t) * 1000
            if record_observer is not None:
                from research_recording import observer_call
                observer_call(record_observer, 'audio', capture)
            if local_stop_check():
                reason, error = 'cancelled', ''
            elif capture.fail_reason:
                reason, error = capture.fail_reason, capture.error
                if reason == 'identity_mismatch':
                    faces = getattr(capture, 'faces', None) or []
                    error = _identity_mismatch_result_error(
                        stage='capture', expected_user=expected_user,
                        observation=faces[-1] if faces else None,
                        prior_error=_observation_error_text(error), seen_l2=seen_l2)
            else:
                reason = None
            if reason:
                timings = {'tts': tts_ms, 'capture': capture_ms,
                           'total': (time.perf_counter() - total_start) * 1000}
                result = C2Result(fail_reason=reason, error=error,
                                   response_start_utc=capture.response_start_utc,
                                   response_end_utc=capture.response_end_utc,
                                   speech_ms=capture.speech_ms, timings_ms=timings, **common)
                if enrollment:
                    self._export_enroll_asr_debug(sentence=sentence, enrollment_retry=enrollment_retry,
                                                  capture=capture, result=result, asr_debug=None)
                return result, None
            show_frame(None, 'Checking voice...')
            if local_stop_check():
                return C2Result(fail_reason='cancelled', **common), None
            asr_debug = {} if enrollment and self.enroll_asr_debug_dir else None
            executor = ThreadPoolExecutor(max_workers=1)
            analysis_t = time.perf_counter()
            if enrollment or rs is None:
                analyze_rules = "plus"
            elif rs.shadow:
                analyze_rules = "plus"
            elif rs.rules == "baseline":
                analyze_rules = "baseline"
            else:
                analyze_rules = "plus"
            future = executor.submit(
                analyze_response,
                capture,
                sentence=sentence,
                expected_user=expected_user,
                gallery=gallery,
                engine=engine,
                config=self.config,
                enrollment=enrollment,
                asr_debug_collector=asr_debug,
                rules_mode=analyze_rules,
                identity_match_threshold=id_match_thr,
                disabled_rules=frozenset(getattr(rs, "disabled_rules", None) or ()) if rs else frozenset(),
            )
            veto, veto_error = '', ''
            last_seen = time.perf_counter()
            active_stop = local_stop_check
            try:
                while not future.done():
                    if active_stop():
                        veto = 'cancelled'
                        break
                    if time.perf_counter() - analysis_t >= self.config.analysis_timeout_s:
                        veto = 'analysis_timeout'
                        break
                    ok, frame, _, stamp = fresh_frame()
                    if ok and frame is not None:
                        observation = face_check(frame, stamp)
                        last_seen = stamp
                        veto = face_failure(observation, expected_user)
                        veto_error = observation.error
                        if veto == 'identity_mismatch':
                            veto_error = _identity_mismatch_result_error(
                                stage='analysis', expected_user=expected_user,
                                observation=observation,
                                prior_error=_observation_error_text(veto_error))
                        if show_frame(frame, 'Checking voice...'):
                            veto = 'cancelled'
                        if veto:
                            break
                    elif time.perf_counter() - last_seen > self.config.max_frame_gap_s:
                        veto = 'face_lost'
                        break
                    if enrollment:
                        if display_only_draw():
                            veto = 'cancelled'
                            break
                    else:
                        time.sleep(.005)
                if veto:
                    if enrollment:
                        _wait_enroll_future(future)
                        try:
                            future.result()
                        except Exception:
                            pass
                    result, embedding = C2Result(fail_reason=veto, error=veto_error, **common), None
                else:
                    result, embedding = future.result()
                    ok, frame, _, stamp = fresh_frame()
                    if ok and frame is not None:
                        observation = face_check(frame, stamp)
                        veto = face_failure(observation, expected_user)
                        if veto:
                            veto_error = observation.error
                            if veto == 'identity_mismatch':
                                veto_error = _identity_mismatch_result_error(
                                    stage='final_check', expected_user=expected_user,
                                    observation=observation,
                                    prior_error=_observation_error_text(veto_error))
                            result, embedding = replace(result, passed=False, fail_reason=veto, face_ok=False,
                                                        error=veto_error), None
                    elif time.perf_counter() - last_seen > self.config.max_frame_gap_s:
                        result, embedding = replace(result, passed=False, fail_reason='face_lost', face_ok=False), None
                    if local_stop_check():
                        result, embedding = C2Result(fail_reason='cancelled', **common), None
            except Exception as exc:
                result, embedding = C2Result(fail_reason='analysis_error', error=f'{type(exc).__name__}: {exc}', **common), None
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            timings = dict(result.timings_ms)
            timings.update(tts=tts_ms, capture=capture_ms,
                           after_speech_to_result=max(0, (time.perf_counter() - (capture.response_end_t or analysis_t)) * 1000),
                           total=(time.perf_counter() - total_start) * 1000)
            result = replace(result, timings_ms=timings)
            if not enrollment and rs is not None and (rs.shadow or rs.rules == "baseline"):
                from research_rule_sets import (
                    VERDICT_ACCEPT,
                    dual_verdict_from_snapshot,
                    format_c2_dual_verdict_console,
                    snapshot_from_c2,
                )

                snap = snapshot_from_c2(
                    capture, result, expected_user=expected_user, min_face_frames=self.config.min_face_frames
                )
                dual = dual_verdict_from_snapshot(snap)
                if rs.shadow:
                    # 12-11 review: a plus-only rule that fired during the lenient shadow
                    # capture (face gap, speech before prompt) still denies S3+.
                    if result.passed and getattr(capture, 'plus_first_fail_reason', ''):
                        result = replace(result, passed=False, fail_reason=capture.plus_first_fail_reason)
                    # 12-11 review: judge B3 with its own full analysis of the same capture;
                    # the S3+ analysis stops early on plus-only rules (no ASR/speaker/lip values).
                    try:
                        b3_res, _ = analyze_response(
                            capture,
                            sentence=sentence,
                            expected_user=expected_user,
                            gallery=gallery,
                            engine=engine,
                            config=self.config,
                            enrollment=False,
                            asr_debug_collector=None,
                            rules_mode='baseline',
                            identity_match_threshold=id_match_thr,
                            disabled_rules=frozenset(getattr(rs, "disabled_rules", None) or ()),
                        )
                        dual.verdict_b3 = VERDICT_ACCEPT if b3_res.passed else 'DENY'
                        dual.verdict_b3_reason = 'c2_b3_ok' if b3_res.passed else (b3_res.fail_reason or '')
                    except Exception as exc:  # noqa: BLE001
                        dual.verdict_b3, dual.verdict_b3_reason = 'DENY', f'b3_analysis_error:{type(exc).__name__}'
                    dual.verdict_plus = VERDICT_ACCEPT if result.passed else "DENY"
                    dual.verdict_plus_reason = (
                        "c2_plus_ok" if result.passed else (result.fail_reason or "")
                    )
                    if snap.plus_first_fail_reason and not dual.plus_first_fail_reason:
                        dual.plus_first_fail_reason = snap.plus_first_fail_reason
                    print(format_c2_dual_verdict_console(dual), flush=True)
                self._last_dual_verdict = dual
            if enrollment:
                self._export_enroll_asr_debug(sentence=sentence, enrollment_retry=enrollment_retry,
                                              capture=capture, result=result,
                                              asr_debug=dict(asr_debug) if asr_debug is not None else None)
            return result, embedding
        finally:
            if injected_recorder is not None:
                injected_recorder.stop()
            _shutdown_utterance_executor()
