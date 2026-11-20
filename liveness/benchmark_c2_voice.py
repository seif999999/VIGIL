"""Public-fixture C2 performance benchmark; never records or calibrates people."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import wave

import numpy as np

from c2_spike import Models, RATE, configure_cuda_libraries, lip_score, speech_mask, stats, wer

REFERENCE = 'And so my fellow Americans ask not what your country can do for you ask what you can do for your country'


def decode(path):
    import av
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format='flt', layout='mono', rate=RATE)
        arrays = [output.to_ndarray().reshape(-1) for frame in container.decode(audio=0)
                  for output in resampler.resample(frame)]
        arrays.extend(x.to_ndarray().reshape(-1) for x in resampler.resample(None))
    return np.concatenate(arrays).astype(np.float32)


def make_clips(models, assets):
    audio = decode(assets / 'jfk.flac')
    segments, _ = models.asr.transcribe(audio, language='en', beam_size=5,
                                      condition_on_previous_text=False, word_timestamps=True)
    words = [w for segment in segments for w in (segment.words or [])]
    transcript = ' '.join(w.word.strip() for w in words)
    if wer(REFERENCE, transcript) != 0:
        raise RuntimeError('Public-fixture alignment transcript differs: ' + transcript)
    definitions = [('ask_not', 5, 14), ('ask_what', 14, 22), ('opening', 0, 5)]
    clips = []
    for label, first, stop in definitions:
        start = max(0, words[first].start - .08)
        end = min(len(audio) / RATE, words[stop-1].end + .08)
        if end - start > 5:
            raise RuntimeError('Fixture phrase exceeds five seconds: ' + label)
        clip = audio[int(start * RATE):int(end * RATE)]
        if len(clip) < 3 * RATE:
            clip = np.pad(clip, (0, 3 * RATE - len(clip)))
        target = ' '.join(REFERENCE.split()[first:stop])
        path = assets / f'c2_fixture_{label}.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(np.clip(clip * 32768, -32768, 32767).astype('<i2').tobytes())
        clips.append((label, clip, target))
    return clips


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path(__file__).resolve().parent / 'c2_spike_assets')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--model', choices=['small.en', 'base.en'], default='small.en')
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dlls = configure_cuda_libraries() if args.device == 'cuda' else []
    models = Models(args.assets, args.device, model_name=args.model, beam_size=1, cpu_threads=4)
    clips = make_clips(models, args.assets)
    records = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for label, audio, target in clips:
            for iteration in range(3):
                at = np.arange(len(audio)) / RATE
                mt = np.arange(0, len(audio) / RATE, 1 / 30)
                # Synthetic visual envelope is used for arithmetic timing only.
                # It is not a biometric sample or a measured lip-separation result.
                mouth = .03 + .02 * np.sin(mt * 7) + .01 * np.sin(mt * 13)
                started = time.perf_counter()
                asr = pool.submit(models.transcribe, audio)
                speaker = pool.submit(models.embedding, audio)
                _, vad_ms = speech_mask(audio)
                lip_t = time.perf_counter()
                lips = lip_score(mt, mouth, at, audio)
                lip_ms = (time.perf_counter() - lip_t) * 1000
                text, asr_ms = asr.result()
                _, feature_ms, speaker_ms = speaker.result()
                total_ms = (time.perf_counter() - started) * 1000
                row = {'clip': label, 'iteration': iteration, 'duration_s': len(audio) / RATE,
                       'target': target, 'asr_text': text, 'wer': wer(target, text),
                       'asr_ms': asr_ms, 'speaker_feature_ms': feature_ms, 'speaker_onnx_ms': speaker_ms,
                       'lip_arithmetic_ms': lip_ms, 'vad_ms': vad_ms, 'analysis_total_ms': total_ms}
                records.append(row)
                print(json.dumps(row), flush=True)
    from skimage.data import astronaut
    import cv2
    portrait = cv2.cvtColor(astronaut(), cv2.COLOR_RGB2BGR)
    face_rows = [models.mouth(portrait) for _ in range(11)]
    result = {'device': args.device, 'model': args.model, 'compute_type': models.asr.model.compute_type,
              'beam_size': 1, 'dll_directories': dlls, 'records': records,
              'summary': {k: stats([r[k] for r in records]) for k in
                          ('asr_ms', 'speaker_feature_ms', 'speaker_onnx_ms', 'lip_arithmetic_ms',
                           'vad_ms', 'analysis_total_ms')},
              'all_wer_zero': all(r['wer'] == 0 for r in records),
              'all_analysis_under_3s': all(r['analysis_total_ms'] <= 3000 for r in records),
              'portrait_face_count': [r[1] for r in face_rows],
              'scrfd_portrait_ms': stats([r[2] for r in face_rows[1:]]),
              'landmark_portrait_ms': stats([r[3] for r in face_rows[1:]]),
              'source': 'https://github.com/openai/whisper/blob/main/tests/jfk.flac',
              'source_sha256': hashlib.sha256((args.assets / 'jfk.flac').read_bytes()).hexdigest(),
              'limits': ['Public speech fixture, not Seif or friend recordings.',
                         'Lip arithmetic uses synthetic mouth data; no lip-separation inference.',
                         'Analysis timing excludes capture/TTS and model startup; face models run during capture.',
                         'Concurrent GPU ASR and CPU speaker measured, not single-model timings.']}
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
