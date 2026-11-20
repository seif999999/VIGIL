import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import preflight_c2 as preflight


class PreflightTests(unittest.TestCase):
    def test_camera_requires_frames_and_always_releases(self):
        camera = Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = (False, None)
        with patch.object(preflight.cv2, 'VideoCapture', return_value=camera):
            with self.assertRaisesRegex(RuntimeError, 'no frames'):
                preflight.check_camera(0)
            camera.read.return_value = (True, np.ones((8, 10, 3)))
            self.assertIn('10x8', preflight.check_camera(0))
        self.assertEqual(camera.release.call_count, 2)

    def test_mic_requires_two_seconds_of_nonzero_samples(self):
        stream = Mock()
        stream.read.return_value = (np.zeros((32000, 1)), False)
        manager = contextlib.nullcontext(stream)
        fake_audio = SimpleNamespace(InputStream=Mock(return_value=manager))
        with patch.dict(sys.modules, sounddevice=fake_audio):
            with self.assertRaisesRegex(RuntimeError, 'no usable signal'):
                preflight.check_mic(7)
            stream.read.return_value = (np.full((32000, 1), 328, dtype=np.int16), False)
            self.assertIn('0.010010', preflight.check_mic(7))
        fake_audio.InputStream.assert_called_with(device=7, samplerate=16000, channels=1, dtype='int16')

    def test_cuda_warmup_also_runs_speaker(self):
        engine = Mock()
        engine.asr.model.compute_type = 'int8_float16'
        with patch.object(preflight, 'C2VoiceRuntime') as runtime:
            runtime.return_value.engine.return_value = engine
            self.assertIn('CUDA ASR', preflight.check_c2_models(Path('assets')))
        runtime.assert_called_once_with(assets=Path('assets'), device='cuda')
        engine.embedding.assert_called_once()

    def test_disk_check_never_creates_log_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'attempt_logs'
            with patch.object(preflight.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)):
                with self.assertRaisesRegex(RuntimeError, '100 MiB'):
                    preflight.check_disk(target)
            self.assertFalse(target.exists())

    def test_main_continues_after_failure_and_returns_nonzero(self):
        output = io.StringIO()
        with (patch.multiple(preflight, check_mic=Mock(), check_tts=Mock(),
                             check_c2_models=Mock(), check_face_model=Mock(), check_disk=Mock()),
              patch.object(preflight, 'check_camera', side_effect=RuntimeError('busy')),
              contextlib.redirect_stdout(output)):
            self.assertEqual(preflight.main([]), 1)
        self.assertIn('FAIL Camera: RuntimeError: busy', output.getvalue())
        self.assertIn('PASS Log disk space:', output.getvalue())
