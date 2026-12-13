"""Check live C2 prerequisites without writing gallery or attempt logs."""
import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from c2_voice import ASSETS, CONFIG, RATE, AudioRecorder
from c2_voice_runtime import C2VoiceRuntime
from challenge1_tts import _LaptopSpeech
from facenet_identity import FaceNetIdentity
from fasnet_liveness import FasNetLiveness
from research_e2e_pad import select_pad_backend

MIN_FREE_BYTES = 100 * 1024 * 1024


def check_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Camera {index} did not open")
        for _ in range(30):
            ok, frame = camera.read()
            if ok and frame is not None and frame.size:
                return f"Camera {index} returned a {frame.shape[1]}x{frame.shape[0]} frame"
        raise RuntimeError(f"Camera {index} opened but returned no frames")
    finally:
        camera.release()


def check_mic(device):
    config = replace(CONFIG, max_record_s=2.0, end_silence_s=3.0)
    recorder = AudioRecorder(mic=device, config=config)
    try:
        recorder.start()
        finished = recorder.done.wait(timeout=4.0)
    finally:
        recorder.stop()
    if recorder.error:
        raise RuntimeError(recorder.error)
    audio, _ = recorder.samples()
    if not finished or len(audio) < RATE * 2:
        raise RuntimeError(f"Expected two seconds of timestamped mono audio, got {len(audio)} samples")
    rms = float(np.sqrt(np.mean(np.square(audio[:RATE * 2], dtype=np.float64))))
    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError(f"Microphone returned no usable signal (RMS {rms})")
    return f"2 s at 16 kHz mono with valid ADC timestamps, RMS {rms:.6f}"


def check_tts():
    import pythoncom

    pythoncom.CoInitialize()
    try:
        engine, backend = _LaptopSpeech._init_engine(None)
        line = "This is the voice preflight check."
        if backend == "sapi_win32com":
            engine.Speak(line, 0)
        elif backend == "pyttsx3":
            engine.say(line)
            engine.runAndWait()
        else:
            raise RuntimeError("No laptop TTS engine available")
        return f"{backend} completed playback"
    finally:
        pythoncom.CoUninitialize()


def check_c2_models(assets):
    start = time.perf_counter()
    engine = C2VoiceRuntime(assets=assets, device="cuda").engine()
    engine.embedding(np.zeros(RATE, dtype=np.float32))
    elapsed = (time.perf_counter() - start) * 1000
    return (f"{elapsed:.0f} ms warm-up, CUDA ASR ({engine.asr.model.compute_type}), "
            "CPU ONNX speaker and landmarks as configured in live C2")


def check_face_model(factory):
    start = time.perf_counter()
    factory().warm_up()
    return f"Warm-up completed in {(time.perf_counter() - start) * 1000:.0f} ms"


def check_disk(path):
    existing = path.resolve()
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Only {free / 2**20:.1f} MiB free; preflight requires 100 MiB")
    return f"{free / 2**20:.0f} MiB free on the log volume (100 MiB minimum)"


def check_hypoc_weights():
    from pad_extra_models import WEIGHTS
    path = WEIGHTS['hypoc_oulu_x255']
    if not path.is_file():
        raise FileNotFoundError(f'Hyp-OC weights missing: {path}')
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mic", type=int)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).resolve().parent / "attempt_logs")
    parser.add_argument("--pad-backend", choices=("hypoc", "fasnet"), default=None)
    args = parser.parse_args(argv)
    backend = select_pad_backend(args.pad_backend)
    checks = (
        ("Camera", lambda: check_camera(args.camera)),
        ("Microphone", lambda: check_mic(args.mic)),
        ("Laptop TTS", check_tts),
        ("C2 models", lambda: check_c2_models(args.assets)),
        ("Hyp-OC weights", check_hypoc_weights),
        *((("Face PAD", lambda: check_face_model(FasNetLiveness)),) if backend == "fasnet" else ()),
        ("FaceNet", lambda: check_face_model(lambda: FaceNetIdentity(backend="onnx"))),
        ("Log disk space", lambda: check_disk(args.log_dir)),
    )
    failed = False
    for label, check in checks:
        print(f"Checking {label}...", flush=True)
        try:
            print(f"PASS {label}: {check()}", flush=True)
        except Exception as exc:
            print(f"FAIL {label}: {type(exc).__name__}: {exc}", flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
