"""Opt-in file-fed C2 recorder; no sound device or robot connection."""
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from c2_voice import AudioRecorder, CONFIG
from c2_spike import RATE, BLOCK


def _env_float(name: str, default: float = 0.0) -> float:
    try:
        return max(0.0, float(os.environ.get(name, str(default)) or default))
    except ValueError:
        return default


def load_audio(path):
    """Decode WAV/MP4 locally through PyAV and normalize to mono PCM16/16 kHz."""
    import av
    chunks = []
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == 'audio'), None)
        if stream is None:
            raise ValueError('Injection file contains no audio stream')
        resampler = av.AudioResampler(format='s16', layout='mono', rate=RATE)
        for frame in container.decode(stream):
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not chunks:
        raise ValueError('Injection audio is empty')
    return np.concatenate(chunks).astype(np.int16)


class AudioInjection:
    def __init__(self, *, file=None, directory=None, fallback=None):
        if file and directory:
            raise ValueError('Choose --c2-audio-file or --c2-audio-dir')
        if fallback and not directory:
            raise ValueError('--c2-audio-fallback requires --c2-audio-dir')
        self.file = Path(file).resolve() if file else None
        self.directory = Path(directory).resolve() if directory else None
        self.fallback = Path(fallback).resolve() if fallback else None
        for path in (self.file, self.fallback):
            if path and (not path.is_file() or path.suffix.lower() not in ('.wav', '.mp4')):
                raise ValueError(f'Expected WAV/MP4 audio file: {path}')
        if self.directory and not self.directory.is_dir():
            raise ValueError(f'Expected audio directory: {self.directory}')
        self.input_source = self.description()

    def description(self):
        return dict(type='file', file=str(self.file or ''), directory=str(self.directory or ''),
                    fallback=str(self.fallback or ''))

    def select(self, sentence_id):
        # Sentence IDs are identifiers, never paths supplied by an external sentence bank.
        if Path(str(sentence_id)).name != str(sentence_id) or '/' in str(sentence_id) or '\\' in str(sentence_id):
            raise ValueError('Invalid sentence id')
        path = self.file
        if self.directory:
            path = next((self.directory / (str(sentence_id) + ext) for ext in ('.wav', '.mp4')
                         if (self.directory / (str(sentence_id) + ext)).is_file()), self.fallback)
        self.input_source = dict(self.description(), sentence_id=sentence_id, selected_file=str(path or ''))
        return path


class FileAudioRecorder(AudioRecorder):
    def __init__(self, audio, *, mic=None, config=CONFIG, clock=time.perf_counter):
        self.lead_s = _env_float('VIGIL_C2_AUDIO_LEAD_S', 0.0)
        if self.lead_s > 0:
            lead_samples = int(round(self.lead_s * RATE))
            audio = np.concatenate([np.zeros(lead_samples, np.int16), np.asarray(audio, np.int16)])
        vad_mode = (os.environ.get('VIGIL_C2_FILE_VAD') or '').strip().lower()
        if vad_mode == 'robot':
            from robot_mic import MIN_SPEECH_RUN_MS
            self.min_speech_run_ms = MIN_SPEECH_RUN_MS
        else:
            self.min_speech_run_ms = 0
        super().__init__(mic='file', config=config, clock=clock)
        self.audio = audio
        self._stop = threading.Event()
        self._thread = None
        self.issued_t = None

    def begin(self, issued_t):
        self.issued_t = issued_t
        self._thread = threading.Thread(target=self._run, name='c2-file-audio', daemon=True)
        self._thread.start()

    def _run(self):
        # Zero-pad through the ordinary VAD silence stop (or ordinary max-record timeout).
        for offset in range(0, int(self.config.max_record_s * RATE), BLOCK):
            stamp = self.issued_t + offset / RATE
            if self._stop.wait(max(0., stamp + BLOCK / RATE - self.clock())):
                return
            data = self.audio[offset:offset + BLOCK]
            if len(data) < BLOCK:
                data = np.pad(data, (0, BLOCK - len(data)))
            self._callback(data, BLOCK, SimpleNamespace(inputBufferAdcTime=stamp), None)
            if self.done.is_set():
                return
        self.done.set()

    def start(self):
        if self._thread is None:
            raise RuntimeError('File recorder must be bound to sentence issue time')

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.)