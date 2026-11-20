"""Blocking C2 interaction using the existing camera and laptop speech engine."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import time

import cv2
import numpy as np

from c2_voice import (CONFIG, C2Result, FaceVerifier, VoiceEngine, analyze_response,
                      capture_response, face_failure, utc_now, voice_centroid)
from challenge1_tts import (laptop_speech_idle, laptop_tts_engine_name,
                            purge_laptop_speech, speak_laptop_only)
from research_e2e_hud import draw_c2_prompt
from research_e2e_perf import unpack_camera_read


class C2VoiceRuntime:
    def __init__(self, *, assets, device='auto', model_name='small.en', mic=None,
                 speak=True, engine_factory=VoiceEngine, config=CONFIG):
        self.assets, self.device, self.model_name = assets, device, model_name
        self.mic, self.speak, self.config = mic, speak, config
        self.engine_factory = engine_factory
        self._engine = None

    def engine(self):
        if self._engine is None:
            self._engine = self.engine_factory(self.assets, device=self.device, model_name=self.model_name)
            # Initialize landmarks before issuing the challenge, not while the mic
            # response window is already consuming the user's first utterance.
            self._engine.mouth_from_bbox(np.full((192, 192, 3), 127, np.uint8), (16, 16, 176, 176))
            self._engine.transcribe(np.zeros(8000, np.float32))
        return self._engine

    def run_utterance(self, sentence, *, expected_user, gallery, enrollment_index,
                      cap, window, detector, fasnet, facenet, poll_key,
                      stop_check, preprocess='scrfd_align', min_query_embed_norm=2.0,
                      enrollment=False):
        total_start = time.perf_counter()
        common = dict(sentence_id=sentence.id, sentence=sentence.text)
        if not enrollment and voice_centroid((gallery.get('identities') or {}).get(expected_user)) is None:
            return C2Result(fail_reason='no_voice_enrollment', **common), None
        if stop_check():
            return C2Result(fail_reason='cancelled', **common), None
        try:
            engine = self.engine()
        except Exception as exc:
            return C2Result(fail_reason='models_unavailable', error=f'{type(exc).__name__}: {exc}', **common), None
        verifier = FaceVerifier(engine=engine, detector=detector, fasnet=fasnet,
                                facenet=facenet, gallery=gallery, enrollment_index=enrollment_index,
                                preprocess=preprocess, min_query_embed_norm=min_query_embed_norm)
        sequence, last_token = 0, None
        latest = np.zeros((480, 640, 3), np.uint8)

        def read_frame():
            nonlocal sequence
            ok, image, token = unpack_camera_read(cap.read())
            if not token:
                sequence += 1
                token = sequence
            return ok, image, token, time.perf_counter()

        def show_frame(image, phase):
            nonlocal latest
            latest = image.copy()
            display = image.copy()
            draw_c2_prompt(display, sentence=sentence.text, message=phase, enrollment=enrollment)
            cv2.imshow(window, display)
            key = poll_key(1) & 255
            return key in (27, ord('q'), ord('Q'), ord('r'), ord('R')) or stop_check()

        ok, frame, _, _ = read_frame()
        if not ok or frame is None:
            return C2Result(fail_reason='face_lost', **common), None
        if show_frame(frame, 'Listen to the sentence.'):
            return C2Result(fail_reason='cancelled', **common), None
        issued_t, issued_utc = time.perf_counter(), utc_now()
        common['issued_utc'] = issued_utc
        tts_start = time.perf_counter()
        if self.speak:
            tts_executor = ThreadPoolExecutor(max_workers=1)
            try:
                purge_laptop_speech()
                if laptop_tts_engine_name() in ('none', 'pending'):
                    return C2Result(fail_reason='tts_unavailable', **common), None
                tts_future = tts_executor.submit(speak_laptop_only, sentence.text, blocking=True)
                tts_last_frame, tts_last_token = time.perf_counter(), None
                while not tts_future.done():
                    if stop_check() or time.perf_counter() - tts_start > 30:
                        purge_laptop_speech()
                        return C2Result(fail_reason='cancelled' if stop_check() else 'tts_unavailable', **common), None
                    ok, image, token, stamp = read_frame()
                    if ok and image is not None and token != tts_last_token:
                        tts_last_token, tts_last_frame = token, stamp
                        reason = face_failure(verifier(image, stamp), expected_user)
                        if reason or show_frame(image, 'Listen to the sentence.'):
                            purge_laptop_speech()
                            return C2Result(fail_reason=reason or 'cancelled', **common), None
                    elif time.perf_counter() - tts_last_frame > self.config.max_frame_gap_s:
                        purge_laptop_speech()
                        return C2Result(fail_reason='face_lost', **common), None
                    time.sleep(.005)
                tts_future.result()
                if not laptop_speech_idle():
                    return C2Result(fail_reason='tts_unavailable', error='laptop_tts_not_finished', **common), None
            except Exception as exc:
                return C2Result(fail_reason='tts_unavailable', error=f'{type(exc).__name__}: {exc}', **common), None
            finally:
                tts_executor.shutdown(wait=False, cancel_futures=True)
        tts_ms = (time.perf_counter() - tts_start) * 1000
        if stop_check():
            return C2Result(fail_reason='cancelled', **common), None
        # Establish a post-TTS sequence barrier. Never treat a previously buffered
        # frame as fresh response evidence. The microphone is not yet open.
        ok, frame, barrier, _ = read_frame()
        last_token = barrier
        if not ok or frame is None:
            return C2Result(fail_reason='face_lost', **common), None
        if show_frame(frame, 'Read the sentence aloud.'):
            return C2Result(fail_reason='cancelled', **common), None
        response_open_t = time.perf_counter()

        def fresh_frame():
            nonlocal last_token
            ok, image, token, stamp = read_frame()
            if token == last_token:
                return False, None, token, stamp
            last_token = token
            return ok, image, token, stamp

        capture_t = time.perf_counter()
        capture = capture_response(read_frame=fresh_frame, observe_frame=verifier, show_frame=show_frame,
                                   expected_user=expected_user, issued_t=issued_t, issued_utc=issued_utc,
                                   response_open_t=response_open_t, mic=self.mic,
                                   stop_check=stop_check, config=self.config)
        capture_ms = (time.perf_counter() - capture_t) * 1000
        show_frame(latest, 'Checking voice...')
        executor = ThreadPoolExecutor(max_workers=1)
        analysis_t = time.perf_counter()
        future = executor.submit(analyze_response, capture, sentence=sentence, expected_user=expected_user,
                                 gallery=gallery, engine=engine, config=self.config, enrollment=enrollment)
        veto, veto_error = '', ''
        last_seen = time.perf_counter()
        try:
            while not future.done():
                if stop_check():
                    veto = 'cancelled'
                    break
                if time.perf_counter() - analysis_t >= self.config.analysis_timeout_s:
                    veto = 'analysis_timeout'
                    break
                ok, frame, _, stamp = fresh_frame()
                if ok and frame is not None:
                    observation = verifier(frame, stamp)
                    last_seen = stamp
                    veto = face_failure(observation, expected_user)
                    veto_error = observation.error
                    if show_frame(frame, 'Checking voice...'):
                        veto = 'cancelled'
                    if veto:
                        break
                elif time.perf_counter() - last_seen > self.config.max_frame_gap_s:
                    veto = 'face_lost'
                    break
                time.sleep(.005)
            if veto:
                result, embedding = C2Result(fail_reason=veto, error=veto_error, **common), None
            else:
                result, embedding = future.result()
                # A final fresh frame closes the interval between recorded face
                # evidence and the ACCEPT decision after analysis completes.
                ok, frame, _, stamp = fresh_frame()
                if ok and frame is not None:
                    observation = verifier(frame, stamp)
                    veto = face_failure(observation, expected_user)
                    if veto:
                        result, embedding = replace(result, passed=False, fail_reason=veto, face_ok=False,
                                                    error=observation.error), None
                elif time.perf_counter() - last_seen > self.config.max_frame_gap_s:
                    result, embedding = replace(result, passed=False, fail_reason='face_lost', face_ok=False), None
        except Exception as exc:
            result, embedding = C2Result(fail_reason='analysis_error', error=f'{type(exc).__name__}: {exc}', **common), None
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        timings = dict(result.timings_ms)
        timings.update(tts=tts_ms, capture=capture_ms,
                       after_speech_to_result=max(0, (time.perf_counter() - (capture.response_end_t or analysis_t)) * 1000),
                       total=(time.perf_counter() - total_start) * 1000)
        return replace(result, timings_ms=timings), embedding
