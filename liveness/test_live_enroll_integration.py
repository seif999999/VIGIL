"""Integration-style live enrollment tests (runner path, real types, mocked I/O)."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from facenet_identity import build_enrollment_index, empty_enrollment_db
from fasnet_liveness import FasNetClass, FasNetResult
from live_enrollment import (
    ENROLL_ANCHOR_MAX_WAIT_S,
    ENROLL_PHRASE_START,
    ENROLL_TIMELINE,
    EnrollSpeechSequencer,
    LIVE_ENROLL_TARGET_COUNT,
    run_live_enroll_loop,
)
from live_runtime import InterruptFlag


def _fake_det(*, face_count: int = 1, decision: str = "FACE_OK"):
    face = SimpleNamespace(
        x1=10,
        y1=10,
        x2=110,
        y2=110,
        bbox=(10, 10, 110, 110),
        landmarks=np.array(
            [[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], dtype=np.float32
        ),
    )
    return SimpleNamespace(
        face_count=face_count,
        decision=SimpleNamespace(value=decision),
        faces=[face] if face_count >= 1 else [],
    )


def _real_fas(real_mass: float = 0.97) -> FasNetResult:
    return FasNetResult(
        is_real=True,
        antispoof_score=real_mass,
        predicted_class=FasNetClass.REAL,
        inference_ms=1.0,
        facial_area_xywh=(0, 0, 80, 80),
        real_score_avg=real_mass,
        spoof_score_combined=1.0 - real_mass,
    )


class RecordingSpeak:
    """Fake TTS: records non-overlapping (start, end) intervals per phrase."""

    def __init__(self, clock: list[float]) -> None:
        self._clock = clock
        self.intervals: list[tuple[str, float, float]] = []
        self._active_end = 0.0

    def __call__(self, text: str, *, blocking: bool = False) -> None:
        start = self._clock[0]
        if start < self._active_end:
            raise AssertionError(f"overlapping speech at {start} before {self._active_end}")
        dur = 0.4 + len(text) * 0.02
        end = start + dur
        self._active_end = end
        self.intervals.append((text, start, end))
        self._clock[0] = end


class RunnerPathEnrollTests(unittest.TestCase):
    """Same wiring as live_research_e2e_auth._try_live_enroll_key."""

    def setUp(self) -> None:
        patch("cv2.imshow").start()
        patch("cv2.namedWindow").start()

    def tearDown(self) -> None:
        patch.stopall()

    def test_slow_first_tts_anchors_timeline_clock(self) -> None:
        t = [0.0]
        speak_starts: list[float] = []
        anchor_at: list[float | None] = [None]
        anchor_event = threading.Event()

        def clock() -> float:
            return t[0]

        def speak(text: str, *, blocking: bool = False) -> None:
            speak_starts.append(t[0])
            if text == ENROLL_PHRASE_START:
                t[0] += 1.2
            t[0] += 0.2

        def on_start(phrase: str) -> None:
            if phrase == ENROLL_PHRASE_START and not anchor_event.is_set():
                anchor_at[0] = clock()
                anchor_event.set()

        speech = EnrollSpeechSequencer(speak_fn=speak, on_playback_start=on_start)
        speech.say(ENROLL_PHRASE_START)
        anchor_event.wait(timeout=ENROLL_ANCHOR_MAX_WAIT_S)
        self.assertIsNotNone(anchor_at[0])
        t0 = float(anchor_at[0])
        for mark, phrase in ENROLL_TIMELINE[1:]:
            t[0] = t0 + mark - 0.01
            speech.say(phrase)
        speech.flush()
        speech.shutdown(flush_first=False)
        self.assertGreaterEqual(len(speech.spoken), 2)

    @patch("live_enrollment.LIVE_ENROLL_TARGET_COUNT", 3)
    @patch("live_enrollment.LIVE_ENROLL_TIMEOUT_S", 2.0)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_empty_gallery_pipeline_succeeds(self, mock_embed: MagicMock) -> None:
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

        def _embed_side_effect(frame_in, lm, onnx_fwd=None, **kwargs):
            e = np.random.randn(128).astype(np.float64)
            e = (e / np.linalg.norm(e) * 8.0).tolist()
            return e, SimpleNamespace(aligned_bgr=frame_in.copy()), 1.0, None

        mock_embed.side_effect = _embed_side_effect
        t = [0.0]

        def clock() -> float:
            return t[0]

        def tick() -> None:
            t[0] += 0.05

        speak = RecordingSpeak(t)
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            tick()
            n["i"] += 1
            if n["i"] > 40:
                return False, None
            return True, np.full_like(frame, n["i"], dtype=np.uint8)

        cap.read.side_effect = read_side_effect
        detector = MagicMock()
        detector.detect.return_value = _fake_det()
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        pipeline_enrollments = empty_enrollment_db()
        self.assertEqual(len(build_enrollment_index(pipeline_enrollments)["matrices"]), 0)
        interrupt = InterruptFlag()
        with tempfile.TemporaryDirectory() as td:
            live_path = Path(td) / "live.json"
            ok, msg = run_live_enroll_loop(
                cap=cap,
                window="t",
                detector=detector,
                fasnet=fasnet,
                facenet=facenet,
                identity="user_1",
                live_path=live_path,
                poll_key=lambda _ms: 0,
                interrupt_check=lambda: interrupt.is_set,
                min_interval_s=0.0,
                speak_fn=speak,
                clock=clock,
            )
            self.assertTrue(ok, msg)
            self.assertTrue(live_path.is_file())

    @patch("live_enrollment.LIVE_ENROLL_TIMEOUT_S", 0.35)
    @patch("live_enrollment.embed_with_scrfd_align")
    def test_failure_prints_dominant_pad_reject(self, mock_embed: MagicMock) -> None:
        mock_embed.return_value = (None, SimpleNamespace(aligned_bgr=None), 0.0, "fail")
        t = [0.0]

        def clock() -> float:
            return t[0]

        speak = RecordingSpeak(t)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        cap = MagicMock()
        n = {"i": 0}

        def read_side_effect():
            n["i"] += 1
            t[0] += 0.08
            return True, frame

        cap.read.side_effect = read_side_effect
        detector = MagicMock()
        detector.detect.return_value = _fake_det()
        fasnet = MagicMock()
        fasnet.analyze_full_frame.return_value = _real_fas()
        facenet = MagicMock()
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            with redirect_stderr(buf):
                ok, _msg = run_live_enroll_loop(
                    cap=cap,
                    window="t",
                    detector=detector,
                    fasnet=fasnet,
                    facenet=facenet,
                    identity="user_1",
                    live_path=Path(td) / "live.json",
                    poll_key=lambda _ms: 0,
                    interrupt_check=lambda: False,
                    min_interval_s=0.0,
                    speak_fn=speak,
                    clock=clock,
                )
        self.assertFalse(ok)
        err = buf.getvalue()
        self.assertIn("reject_summary", err)
        self.assertIn("scrfd_align", err)

    def test_enroll_timeline_phrases_do_not_overlap(self) -> None:
        t = [0.0]
        speak = RecordingSpeak(t)
        seq = EnrollSpeechSequencer(speak_fn=speak)
        from live_enrollment import ENROLL_TIMELINE

        for mark, phrase in ENROLL_TIMELINE:
            t[0] = mark
            seq.say(phrase)
        seq.flush()
        seq.shutdown(flush_first=False)
        for i in range(1, len(speak.intervals)):
            _p0, _s0, e0 = speak.intervals[i - 1]
            _p1, s1, _e1 = speak.intervals[i]
            self.assertGreaterEqual(s1, e0 - 1e-9)


if __name__ == "__main__":
    unittest.main()
