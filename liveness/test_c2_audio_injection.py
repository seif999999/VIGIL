"""File-fed capture tests without microphone, models or robot."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock
import wave

import numpy as np

from c2_audio_injection import AudioInjection, FileAudioRecorder, load_audio
from c2_voice import CONFIG, Sentence
from c2_voice_runtime import C2VoiceRuntime


class AudioInjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def wav(self, name='1.wav', rate=8000):
        path = self.root/name
        with wave.open(str(path), 'wb') as out:
            out.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
            out.writeframes(np.full((rate, 2), 1000, np.int16).tobytes())
        return path

    def test_wav_downmix_and_resample(self):
        pcm = load_audio(self.wav())
        self.assertEqual((pcm.dtype, len(pcm)), (np.dtype('int16'), 16000))
        self.assertTrue(np.max(np.abs(pcm)) > 0)

    def test_mp4_decode(self):
        import av
        path = self.root/'1.mp4'
        with av.open(str(path), 'w') as out:
            stream = out.add_stream('aac', rate=16000)
            frame = av.AudioFrame.from_ndarray(np.full((1, 16000), .1, np.float32), format='fltp', layout='mono')
            frame.sample_rate = 16000
            for packet in stream.encode(frame):
                out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)
        self.assertGreaterEqual(len(load_audio(path)), 16000)

    def test_sentence_selection_fallback_missing_and_validation(self):
        matched, fallback = self.wav(), self.wav('fallback.wav')
        source = AudioInjection(directory=self.root, fallback=fallback)
        self.assertEqual(source.select(1), matched)
        self.assertEqual(source.select(2), fallback)
        self.assertEqual(source.input_source['selected_file'], str(fallback))
        self.assertIsNone(AudioInjection(directory=self.root).select(2))
        with self.assertRaises(ValueError): AudioInjection(file=matched, directory=self.root)
        with self.assertRaises(ValueError): AudioInjection(fallback=fallback)
        with self.assertRaises(ValueError): source.select('../escape')

    def test_missing_sentence_fails_without_models_or_capture(self):
        runtime = C2VoiceRuntime(assets=self.root, speak=False)
        runtime.audio_injection = AudioInjection(directory=self.root)
        with patch.object(runtime, 'engine', side_effect=AssertionError('model load')):
            result, capture = runtime.run_utterance(Sentence(2, 'test'), expected_user='person',
                gallery={}, enrollment_index=None, cap=None, window=None, detector=None,
                fasnet=None, facenet=None, poll_key=None, stop_check=lambda: False)
        self.assertEqual(result.fail_reason, 'inject_audio_missing')
        self.assertIsNone(capture)

    def test_recorder_uses_issue_time_exact_sample_clock_and_vad_stop(self):
        config = replace(CONFIG, max_record_s=1., end_silence_s=.06)
        recorder = FileAudioRecorder(np.ones(480*2, np.int16), config=config, clock=lambda: 200.)
        recorder.issued_t = 100.
        recorder.vad = Mock()
        recorder.vad.is_speech.side_effect = [True, True, False, False]
        recorder._run()
        audio, stamps = recorder.samples()
        self.assertEqual(len(audio), 480*4)
        self.assertEqual(stamps[0], 100.)
        self.assertAlmostEqual(stamps[-1], 100.+(len(audio)-1)/16000)
        self.assertEqual(recorder.speech_ms, 60)
        self.assertTrue(recorder.ended_by_silence)
        self.assertTrue(recorder.done.is_set())

    def test_lead_silence_prepends_zeros(self):
        from robot_mic import OPEN_GUARD_S
        os.environ['VIGIL_C2_AUDIO_LEAD_S'] = str(OPEN_GUARD_S)
        try:
            pcm = np.arange(480, dtype=np.int16)
            recorder = FileAudioRecorder(pcm, config=replace(CONFIG, max_record_s=.05))
            self.assertAlmostEqual(recorder.lead_s, OPEN_GUARD_S)
            lead = int(round(OPEN_GUARD_S * 16000))
            self.assertEqual(len(recorder.audio), lead + len(pcm))
            self.assertTrue(np.all(recorder.audio[:lead] == 0))
            self.assertTrue(np.array_equal(recorder.audio[lead:], pcm))
        finally:
            os.environ.pop('VIGIL_C2_AUDIO_LEAD_S', None)

    def test_robot_vad_ignores_short_noise_burst(self):
        from robot_mic import MIN_SPEECH_RUN_MS
        os.environ['VIGIL_C2_FILE_VAD'] = 'robot'
        try:
            config = replace(CONFIG, max_record_s=1., end_silence_s=.06)
            speech_blocks = int(MIN_SPEECH_RUN_MS / 30) + 2
            pattern = [True] * 2 + [False] * 2 + [True] * speech_blocks + [False] * 3
            recorder = FileAudioRecorder(np.ones(480 * len(pattern), np.int16),
                                         config=config, clock=lambda: 100.)
            recorder.vad = Mock()
            recorder.vad.is_speech.side_effect = pattern
            recorder.issued_t = 100.
            recorder._run()
            self.assertGreater(recorder.speech_ms, MIN_SPEECH_RUN_MS)
            self.assertTrue(recorder.ended_by_silence)
        finally:
            os.environ.pop('VIGIL_C2_FILE_VAD', None)

    def test_runtime_binds_file_recorder_to_issue_and_stops_it(self):
        from c2_voice import C2Result
        from test_c2_voice import gallery, capture
        from unittest.mock import MagicMock
        runtime = C2VoiceRuntime(assets=self.root, speak=False)
        runtime._engine = MagicMock()
        runtime.audio_injection = AudioInjection(file=self.wav())
        cap = MagicMock()
        cap.read.return_value = (True, np.zeros((32, 32, 3), np.uint8), 1)
        recorder = MagicMock()
        def record(**kwargs):
            self.assertIs(kwargs['recorder_factory'](mic=None), recorder)
            recorder.begin.assert_called_once_with(kwargs['issued_t'])
            self.assertEqual(kwargs['response_open_t'], kwargs['issued_t'])
            return replace(capture(), fail_reason='no_speech')
        with patch('c2_audio_injection.FileAudioRecorder', return_value=recorder), \
             patch('c2_voice_runtime.FaceVerifier'), \
             patch('c2_voice_runtime.capture_response', side_effect=record), \
             patch('c2_voice_runtime.cv2.imshow'):
            result, _ = runtime.run_utterance(Sentence(1, 'Test sentence.'), expected_user='seif',
                gallery=gallery(), enrollment_index={}, cap=cap, window='test', detector=None,
                fasnet=None, facenet=None, poll_key=lambda _: -1, stop_check=lambda: False)
        self.assertEqual(result.fail_reason, 'no_speech')
        recorder.stop.assert_called_once()

    def test_batch_pass_through_and_cli_defaults(self):
        from inject_batch import runner_command
        from live_research_e2e_auth import build_arg_parser
        parser = build_arg_parser()
        self.assertIsNone(parser.parse_args([]).c2_audio_file)
        args = parser.parse_args(['--mode', 'voice_only', '--c2-audio-dir', str(self.root),
                                  '--c2-audio-fallback', str(self.wav())])
        args.label, args.attack_type, args.record_dir = 'SCREEN', 'inject_deepfake', None
        cmd = runner_command(self.root/'video.mp4', args, self.root/'logs')
        self.assertIn('--c2-audio-dir', cmd)
        self.assertIn('--c2-audio-fallback', cmd)

    def test_audio_provenance_is_opt_in_and_written_to_both_logs(self):
        import json
        from live_research_e2e_auth import AttemptState, _init_attempt_session
        from session_research_log import build_session_attempt_record, SessionResearchLabels
        from research_recording import AttemptRecorder
        attempt = AttemptState(auth_mode='voice_only')
        _init_attempt_session(attempt)
        kwargs = dict(mode='voice_only', interaction_mode='generic', labels=SessionResearchLabels(),
                      final_decision='DENY', reason='test')
        self.assertNotIn('audio_input_source', build_session_attempt_record(attempt, **kwargs))
        attempt.audio_input_source = dict(type='file', selected_file=str(self.wav()))
        rec = AttemptRecorder(self.root/'records', attempt, labels=kwargs['labels'], thresholds={}, camera_source='file:video.mp4')
        rec.finish('DENY', 'test')
        rec.close(10)
        meta = json.loads((Path(attempt.record_path)/'meta.json').read_text())
        self.assertEqual(meta['audio_input_source'], attempt.audio_input_source)
        self.assertEqual(build_session_attempt_record(attempt, **kwargs)['audio_input_source'], attempt.audio_input_source)


if __name__ == '__main__':
    unittest.main()

