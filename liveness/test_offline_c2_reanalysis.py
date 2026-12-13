"""Unit tests for offline_c2_reanalysis (no model loads)."""
from __future__ import annotations

import csv
import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from c2_spike import BLOCK, RATE
from robot_mic import BLOCK_S

from c2_voice import CONFIG

from offline_c2_reanalysis import (
    dedup_consecutive_jpeg_rows,
    parse_c2_live_timing,
    read_wav_pcm16,
    rebuild_audio_timeline,
    resolve_c2_config,
    select_c2_frame_rows,
    verify_robot_mic_frames_clock,
    vad_speech_span_blocks,
)


def _write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(RATE)
        fh.writeframes(pcm.tobytes())


def _speech_like_block() -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.integers(-8000, 8000, size=BLOCK, dtype=np.int16))


class VadTimelineTests(unittest.TestCase):
    def test_vad_finds_onset_and_end(self) -> None:
        blocks = []
        blocks.extend([np.zeros(BLOCK, np.int16) for _ in range(8)])
        blocks.extend([_speech_like_block() for _ in range(14)])
        blocks.extend([np.zeros(BLOCK, np.int16) for _ in range(40)])
        pcm = np.concatenate(blocks)
        onset, end_b, speech_ms, ended = vad_speech_span_blocks(pcm)
        self.assertEqual(onset, 8)
        self.assertGreaterEqual(speech_ms, 300)
        self.assertTrue(ended)
        self.assertIsNotNone(end_b)

    def test_rebuild_matches_logged_perf(self) -> None:
        blocks = []
        blocks.extend([np.zeros(BLOCK, np.int16) for _ in range(5)])
        blocks.extend([_speech_like_block() for _ in range(12)])
        blocks.extend([np.zeros(BLOCK, np.int16) for _ in range(30)])
        pcm = np.concatenate(blocks)
        onset, end_b, _, _ = vad_speech_span_blocks(pcm)
        assert onset is not None and end_b is not None
        wav_start = 9000.0
        logged_start = wav_start + onset * BLOCK_S
        logged_end = wav_start + (end_b + 1) * BLOCK_S
        tl = rebuild_audio_timeline(pcm, logged_start_t=logged_start, logged_end_t=logged_end)
        self.assertEqual(tl.check, "ok")
        self.assertAlmostEqual(tl.response_start_t, logged_start, places=3)
        self.assertAlmostEqual(tl.response_end_t, logged_end, places=3)

    def test_timeline_mismatch_flagged(self) -> None:
        pcm = np.concatenate([_speech_like_block() for _ in range(20)])
        tl = rebuild_audio_timeline(pcm, logged_start_t=100.0, logged_end_t=200.0)
        self.assertEqual(tl.check, "timeline_mismatch")


class FrameSelectionTests(unittest.TestCase):
    def test_dedup_and_select(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "frames"
            frames.mkdir()
            a = b"\xff\xd8\xff\xd9"
            b = b"\xff\xd8\xff\xda"
            (frames / "000010.jpg").write_bytes(a)
            (frames / "000011.jpg").write_bytes(a)
            (frames / "000012.jpg").write_bytes(b)
            rows = [
                {"frame_idx": "10", "perf_t": "100.0", "c2_sentence_id": "3"},
                {"frame_idx": "11", "perf_t": "100.5", "c2_sentence_id": "3"},
                {"frame_idx": "12", "perf_t": "101.0", "c2_sentence_id": "3"},
                {"frame_idx": "13", "perf_t": "102.0", "c2_sentence_id": "4"},
            ]
            selected = select_c2_frame_rows(rows, sentence_id=3, t_min=99.0, t_max=101.5)
            deduped = dedup_consecutive_jpeg_rows(selected, frames)
            self.assertEqual(len(deduped), 2)
            self.assertEqual(deduped[0]["frame_idx"], "10")
            self.assertEqual(deduped[1]["frame_idx"], "12")


class EventsParseTests(unittest.TestCase):
    def test_parse_perf_times(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp)
            events = [
                {
                    "event": "c2_sentence_issued",
                    "perf_t": 10.0,
                    "sentence_id": 2,
                    "expected_identity": "seif6",
                    "utc": "2026-01-01T00:00:00+00:00",
                },
                {"event": "c2_issued", "perf_t": 10.1, "sentence_id": 2},
                {"event": "c2_response_start", "perf_t": 12.0},
                {"event": "c2_response_end", "perf_t": 14.0},
                {
                    "event": "c2_result",
                    "perf_t": 15.0,
                    "fields": {"c2_passed": True, "c2_lipsync_lag_ms": -290},
                },
            ]
            (record / "events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n",
                encoding="utf-8",
            )
            timing = parse_c2_live_timing(record)
            self.assertIsNotNone(timing)
            assert timing is not None
            self.assertEqual(timing.sentence_id, 2)
            self.assertEqual(timing.expected_identity, "seif6")
            self.assertEqual(timing.response_start_t, 12.0)


class LiveDayConfigTests(unittest.TestCase):
    def test_live_day_override(self) -> None:
        cfg = resolve_c2_config("live-day")
        self.assertIsNot(cfg, CONFIG)
        self.assertEqual(cfg.speaker_cosine_min, 0.65)
        self.assertEqual(cfg.challenge_max_word_errors, 0)
        self.assertEqual(cfg.lip_correlation_min, CONFIG.lip_correlation_min)
        self.assertNotEqual(cfg.speaker_cosine_min, CONFIG.speaker_cosine_min)


class ClockVerifyTests(unittest.TestCase):
    def test_clock_alignment(self) -> None:
        verify_robot_mic_frames_clock()


class WavReadTests(unittest.TestCase):
    def test_read_mono_pcm16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            pcm = np.zeros(BLOCK * 3, dtype=np.int16)
            _write_wav(path, pcm)
            out = read_wav_pcm16(path)
            self.assertEqual(len(out), BLOCK * 3)


if __name__ == "__main__":
    unittest.main()