"""Opt-in real-time digital injection. TODO: issue-time C2 audio buffering.

Starting an audio file at recorder.start() would shift the attack timeline;
C2 audio injection is intentionally deferred until issue/TTS barriers are handled.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import threading
import time

import cv2

def _env_float(name):
    import os
    try:
        return max(0.0, float(os.environ.get(name, "0") or 0))
    except ValueError:
        return 0.0


def _fill_gap_s():
    import os
    try:
        return max(0.0, float(os.environ.get("VIGIL_FILE_FILL_GAP_S", "0") or 0))
    except ValueError:
        return 0.0


class FileCapture:
    """Single-consumer capture, paced by source intervals with no catch-up bursts.

    At EOF, block for two seconds with the last image cached by LatestFrameReader.
    That image retains its sequence: the hold does not create fresh PAD evidence.
    """
    def __init__(self, path, *, loop=False, stop_event=None,
                 clock=time.perf_counter, sleep=None):
        self.path = Path(path).expanduser()
        self.loop = loop
        self._clock, self._sleep = clock, sleep
        self._closed = threading.Event()
        self._session_stop = stop_event
        self.end_of_stream = False
        self._video = None
        self._files = []
        self._times = None
        self._index = 0
        self._last_delivery = self._last_offset = None
        self._shape = None
        if self.path.is_dir():
            self._files = sorted(p for p in self.path.iterdir()
                                 if p.suffix.lower() in ('.jpg', '.jpeg'))
            if not self._files:
                raise ValueError(f'No JPEG frames in {self.path}')
            timing = self.path / 'frames.csv'
            if not timing.exists():
                timing = self.path.parent / 'frames.csv'
            if timing.exists():
                with timing.open(encoding='utf-8-sig', newline='') as fh:
                    rows = list(csv.DictReader(fh))
                stamps = {int(r['frame_idx']): float(r['perf_t']) for r in rows}
                values = [stamps[int(p.stem)] for p in self._files]
                if (not all(math.isfinite(t) for t in values)
                        or any(b <= a for a, b in zip(values, values[1:]))):
                    raise ValueError(f'Invalid frame timing in {timing}')
                self._times = [t - values[0] for t in values]
            self.fps = 15.0
        else:
            if not self.path.is_file() or self.path.suffix.lower() not in ('.mp4', '.mov', '.avi'):
                raise ValueError(f'Expected mp4/mov/avi or JPEG directory: {self.path}')
            self._video = cv2.VideoCapture(str(self.path))
            if not self._video.isOpened():
                self._video.release()
                raise ValueError(f'Cannot decode video: {self.path}')
            self.fps = float(self._video.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(self.fps) or self.fps <= 0:
                self.fps = 15.0

    def _halted(self):
        return self._closed.is_set() or (self._session_stop is not None
                                       and self._session_stop.is_set())

    def _wait_until(self, deadline):
        while not self._halted():
            delay = deadline - self._clock()
            if delay <= 0:
                return True
            if self._sleep is not None:
                self._sleep(min(delay, .02))
            else:
                self._closed.wait(min(delay, .02))
        return False

    def _decode(self):
        if self._video is not None:
            return self._video.read()
        if self._index >= len(self._files):
            return False, None
        frame = cv2.imread(str(self._files[self._index]))
        if frame is None:
            self.error = f'Cannot decode JPEG: {self._files[self._index]}'
            self.end_of_stream = True
            return False, None
        return True, frame

    def read(self):
        if self._halted() or self.end_of_stream:
            return False, None
        ok, frame = self._decode()
        if not ok or frame is None:
            if self.loop and self._last_delivery is not None:
                if self._video is not None:
                    self._video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._index, self._last_offset = 0, None
                ok, frame = self._decode()
            if not ok or frame is None:
                # 12-11 replay option (off by default): VIGIL_FILE_HOLD_END_S=<s> keeps showing
                # the last frame after the recording ends (a paused phone / held print), so
                # later steps (recenter, post window) are judged instead of ending INCOMPLETE.
                hold = _env_float("VIGIL_FILE_HOLD_END_S")
                if hold > 0 and getattr(self, "_last_frame", None) is not None and self._last_delivery is not None:
                    if getattr(self, "_end_t", None) is None:
                        self._end_t = self._last_delivery
                    step = _fill_gap_s() or 1 / self.fps
                    if self._last_delivery + step - self._end_t <= hold:
                        if not self._wait_until(self._last_delivery + step):
                            return False, None
                        self._last_delivery += step
                        self.held_end_frames = getattr(self, "held_end_frames", 0) + 1
                        return True, self._last_frame.copy()
                if self._last_delivery is not None:
                    self._wait_until(self._last_delivery + 1 / self.fps + 2.0)
                self.end_of_stream = True
                return False, None
        offset = self._times[self._index] if self._times is not None else self._index / self.fps
        # 12-11 replay option (off by default): recordings miss frames while the live runner
        # was blocked (e.g. robot TTS). VIGIL_FILE_FILL_GAP_S=<s> re-delivers the last frame
        # every <s> seconds inside such gaps so the replayed runner does not see a camera stall.
        fill = _fill_gap_s()
        if (fill > 0 and self._last_delivery is not None and self._last_offset is not None
                and getattr(self, "_last_frame", None) is not None
                and offset - self._last_offset > fill):
            if not self._wait_until(self._last_delivery + fill):
                return False, None
            self._last_delivery += fill
            self._last_offset += fill
            self.filled_frames = getattr(self, "filled_frames", 0) + 1
            return True, self._last_frame.copy()
        if self._last_delivery is not None:
            delta = (offset - self._last_offset if self._last_offset is not None
                     else 1 / self.fps)
            if not self._wait_until(self._last_delivery + delta):
                return False, None
        self._last_delivery, self._last_offset = self._clock(), offset
        self._index += 1
        self._shape = frame.shape
        self._last_frame = frame
        return True, frame

    def isOpened(self):
        return not self._halted() and not self.end_of_stream

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self._index
        if self._video is not None:
            return self._video.get(prop)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return len(self._files)
        if self._shape is not None:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return self._shape[1]
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return self._shape[0]
        return 0.0

    def set(self, prop, value):
        # Seeking/rate changes would break real-time pacing.
        return False

    def release(self):
        self._closed.set()
        if self._video is not None:
            self._video.release()
