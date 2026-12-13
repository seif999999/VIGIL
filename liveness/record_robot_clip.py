"""Record attack-source material through the ROBOT camera (+ robot mic).

Research tool only; does not touch the auth pipeline or galleries.

  --script sentences : shows each C2 challenge sentence on screen in turn
                       (SPACE = next sentence). Saves per-sentence <id>.wav
                       (16 kHz mono, robot mic) + <id>.avi (robot camera),
                       ready for --c2-audio-dir injection.
  --script turn_left / turn_right : on-screen cues: frontal 7 s, turn and hold
                       3 s, back frontal 8 s. Saves one .avi (+ .wav).
  --script free --seconds N : plain recording.

Example:
  .venv_auth\\Scripts\\python.exe -B record_robot_clip.py --robot-ip 192.168.1.6 --script sentences --out ..\\robot_eval_20261207\\attack_src
"""
from __future__ import annotations

import argparse
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np

from c2_sentences import CHALLENGES
from c2_spike import RATE

TURN_CUES = [(7.0, 'LOOK STRAIGHT'), (3.0, 'TURN {dir} AND HOLD'), (8.0, 'LOOK STRAIGHT')]


class AudioTap:
    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()
        self.chunks: list[tuple[float, np.ndarray]] = []
        stream.subscribe(self._cb)

    def _cb(self, stamp, block, lag):
        with self.lock:
            self.chunks.append((float(stamp), np.array(block, dtype=np.int16)))

    def between(self, t0: float, t1: float) -> np.ndarray:
        with self.lock:
            parts = [b for s, b in self.chunks if t0 <= s < t1]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)


def write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.astype(np.int16).tobytes())


def write_video(path: Path, frames: list[tuple[float, np.ndarray]]) -> None:
    if not frames:
        return
    ts = [t for t, _ in frames]
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 10.0
    h, w = frames[0][1].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), max(1.0, fps), (w, h))
    for _, f in frames:
        vw.write(f)
    vw.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot-ip', required=True)
    ap.add_argument('--script', choices=['sentences', 'turn_left', 'turn_right', 'free'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--no-mic', action='store_true')
    ap.add_argument('--robot-force', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from yanshee_robot_camera import open_yanshee_robot_camera
    cap, _ = open_yanshee_robot_camera(a.robot_ip, force=a.robot_force)
    tap = stream = None
    if not a.no_mic:
        from robot_mic import RobotMicStream
        stream = RobotMicStream(a.robot_ip)
        stream.start()
        tap = AudioTap(stream)
    clock = time.perf_counter
    win = 'record_robot_clip'
    frames: list[tuple[float, np.ndarray]] = []

    def show(frame, lines, color=(0, 200, 255)):
        disp = frame.copy()
        for i, line in enumerate(lines):
            cv2.putText(disp, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow(win, disp)
        return cv2.waitKey(1) & 0xFF

    try:
        if a.script == 'sentences':
            i = 0
            seg_start = clock()
            seg_frames: list[tuple[float, np.ndarray]] = []
            print('SPACE = next sentence, Q = quit. Read each sentence once, then press SPACE.')
            while i < len(CHALLENGES):
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                now = clock()
                seg_frames.append((now, frame))
                key = show(frame, [f'Sentence {i + 1}/{len(CHALLENGES)}  (SPACE = next, Q = quit)',
                                   CHALLENGES[i][:45], CHALLENGES[i][45:]])
                if key in (ord('q'), ord('Q')):
                    break
                if key == ord(' '):
                    sid = i + 1
                    write_video(a.out / f'{sid}.avi', seg_frames)
                    if tap is not None:
                        write_wav(a.out / f'{sid}.wav', tap.between(seg_start, now))
                    print(f'saved sentence {sid}: {len(seg_frames)} frames, {now - seg_start:.1f} s')
                    i += 1
                    seg_start, seg_frames = clock(), []
        else:
            if a.script == 'free':
                cues = [(a.seconds, 'RECORDING')]
            else:
                d = 'LEFT' if a.script == 'turn_left' else 'RIGHT'
                cues = [(s, t.format(dir=d)) for s, t in TURN_CUES]
            t0 = clock()
            bounds, acc = [], 0.0
            for s, text in cues:
                acc += s
                bounds.append((acc, text))
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                el = clock() - t0
                if el >= bounds[-1][0]:
                    break
                text = next(t for b, t in bounds if el < b)
                frames.append((clock(), frame))
                if show(frame, [f'{text}   {el:4.1f}s']) in (ord('q'), ord('Q')):
                    break
            write_video(a.out / f'{a.script}.avi', frames)
            if tap is not None:
                write_wav(a.out / f'{a.script}.wav', tap.between(t0, clock()))
            print(f'saved {a.script}: {len(frames)} frames')
    finally:
        if stream is not None:
            stream.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
