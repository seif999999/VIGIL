"""Offline Challenge 2 re-analysis on the original live perf timeline.

Rebuilds each robot_eval voice capture from ``events.jsonl`` timing, ``audio.wav``,
and ``frames.csv`` + JPEGs, then runs the same ``analyze_response`` paths as live
shadow mode (B3 baseline + S3+ plus). See replay desync motivation in RECORDING_REPLAY.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import wave
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from auth_pipeline import FriendAuthPipeline
from c2_spike import BLOCK, RATE
from c2_voice import (
    CONFIG,
    C2Config,
    CHALLENGE_SENTENCES,
    FaceVerifier,
    Sentence,
    VoiceCapture,
    analyze_response,
    face_failure,
    voice_centroid,
)
from facenet_identity import build_enrollment_index
from live_enrollment import DEFAULT_LIVE_ENROLLMENTS_PATH, load_live_enrollments
from live_research_e2e_auth import create_scrfd_detector
from replay_rule_sets import (
    AttemptRef,
    collect_attempts,
    corrected_labels,
    infer_day,
    parse_label_corrections,
    summary_rows,
    validate_correction_keys,
    write_summary,
)
from research_e2e_pad import HypOCWorker, hypoc_real_min, select_pad_backend
from research_rule_sets import VERDICT_ACCEPT, VERDICT_DENY
from robot_mic import BLOCK_S, MIN_SPEECH_RUN_MS, OPEN_GUARD_S

TIMELINE_TOLERANCE_S = 0.035
EDGE_LAG_MARGIN_MS = 10
VERDICT_UNKNOWN = "UNKNOWN"

C2_CONFIG_CHOICES = ("default", "live-day", "lag600", "lag1000", "ctr-480")


def resolve_c2_config(name: str | None) -> C2Config:
    """Preset overrides applied via ``dataclasses.replace`` (defaults in ``c2_voice`` unchanged)."""
    key = (name or "default").strip().lower()
    if key == "default":
        return CONFIG
    if key == "live-day":
        return replace(
            CONFIG,
            speaker_cosine_min=0.65,
            challenge_max_word_errors=0,
        )
    if key.startswith("ctr"):
        # Diagnostic: shift the +-300 ms lip-sync search window, e.g. ctr-480.
        return replace(CONFIG, lip_lag_center_ms=int(key[3:]))
    if key.startswith("lag"):
        # Diagnostic: widen the lip-sync lag search, e.g. lag1000 = +-1000 ms.
        return replace(CONFIG, max_lip_lag_ms=int(key[3:]))
    raise ValueError(f"unknown --config {name!r}; choose from {C2_CONFIG_CHOICES}")


RESULT_FIELDS = (
    "attempt_id",
    "day",
    "participant",
    "scenario_label",
    "attack_type",
    "label",
    "sentence_id",
    "verdict_b3",
    "verdict_b3_reason",
    "verdict_plus",
    "verdict_plus_reason",
    "plus_first_fail_reason",
    "wer",
    "word_errors",
    "speaker_score",
    "lipsync_score",
    "lipsync_lag_ms",
    "onset_from_open_s",
    "live_c2_passed",
    "live_fail_reason",
    "live_lip",
    "live_speaker",
    "live_wer",
    "timeline_check",
    "n_frames",
    "error",
)


@dataclass
class C2LiveTiming:
    sentence_id: int | None
    expected_identity: str
    issued_t: float | None
    issued_utc: str
    response_start_t: float | None
    response_end_t: float | None
    c2_result_t: float | None
    live_fields: dict


@dataclass
class AudioTimeline:
    wav_start_perf: float
    response_start_t: float
    response_end_t: float
    speech_ms: int
    ended_by_silence: bool
    onset_block: int
    check: str
    error: str = ""


@dataclass
class OfflineMetrics:
    asr_text: str = ""
    wer: float | None = None
    word_errors: int | None = None
    speaker_score: float | None = None
    lipsync_score: float | None = None
    lipsync_lag_ms: int | None = None


def verify_robot_mic_frames_clock() -> None:
    """Robot mic block stamps and frames.csv perf_t share laptop ``time.perf_counter``."""
    import inspect
    import time as _time

    from robot_mic import RobotMicStream
    import research_recording as rr

    clock_default = inspect.signature(RobotMicStream.__init__).parameters["clock"].default
    if clock_default is not _time.perf_counter:
        raise RuntimeError(
            "RobotMicStream default clock is not time.perf_counter; "
            "offline C2 timeline alignment is invalid"
        )
    frame_src = Path(rr.__file__).read_text(encoding="utf-8")
    if "now = time.perf_counter()" not in frame_src:
        raise RuntimeError("research_recording.frame() no longer stamps perf_t with time.perf_counter")


def read_wav_pcm16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as fh:
        if fh.getnchannels() != 1 or fh.getsampwidth() != 2 or fh.getframerate() != RATE:
            raise ValueError(f"audio.wav must be {RATE} Hz mono PCM16, got {path}")
        raw = fh.readframes(fh.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


def vad_speech_span_blocks(
    pcm: np.ndarray,
    *,
    config=CONFIG,
) -> tuple[int | None, int | None, int, bool]:
    """Mirror ``AudioRecorder`` / ``RobotMicRecorder`` VAD (webrtcvad mode 2, 30 ms blocks)."""
    import webrtcvad

    vad = webrtcvad.Vad(2)
    trim = len(pcm) - (len(pcm) % BLOCK)
    if trim <= 0:
        return None, None, 0, False
    pcm = pcm[:trim]
    n_blocks = len(pcm) // BLOCK
    start_block: int | None = None
    end_block: int | None = None
    speech_ms = 0
    silence_ms = 0
    ended_by_silence = False
    for bi in range(n_blocks):
        block = pcm[bi * BLOCK:(bi + 1) * BLOCK]
        if vad.is_speech(block.tobytes(), RATE):
            if start_block is None:
                start_block = bi
            end_block = bi
            speech_ms += 30
            silence_ms = 0
        elif start_block is not None:
            silence_ms += 30
        if start_block is not None and silence_ms >= int(config.end_silence_s * 1000):
            if speech_ms < MIN_SPEECH_RUN_MS:
                start_block = end_block = None
                speech_ms = silence_ms = 0
            else:
                ended_by_silence = True
                break
        if (bi + 1) * BLOCK_S >= config.max_record_s and start_block is not None:
            break
    return start_block, end_block, speech_ms, ended_by_silence


def rebuild_audio_timeline(
    pcm: np.ndarray,
    *,
    logged_start_t: float,
    logged_end_t: float,
    config=CONFIG,
) -> AudioTimeline:
    onset, end_b, speech_ms, ended_by_silence = vad_speech_span_blocks(pcm, config=config)
    if onset is None or end_b is None:
        return AudioTimeline(
            wav_start_perf=0.0,
            response_start_t=0.0,
            response_end_t=0.0,
            speech_ms=0,
            ended_by_silence=False,
            onset_block=-1,
            check="timeline_mismatch",
            error="vad_no_speech",
        )
    wav_start = float(logged_start_t) - onset * BLOCK_S
    response_start_t = wav_start + onset * BLOCK_S
    response_end_t = wav_start + (end_b + 1) * BLOCK_S
    check = "ok"
    err = ""
    if abs(response_start_t - logged_start_t) > TIMELINE_TOLERANCE_S:
        check = "timeline_mismatch"
        err = err or "start_mismatch"
    if abs(response_end_t - logged_end_t) > TIMELINE_TOLERANCE_S:
        check = "timeline_mismatch"
        err = err or "end_mismatch"
    return AudioTimeline(
        wav_start_perf=wav_start,
        response_start_t=response_start_t,
        response_end_t=response_end_t,
        speech_ms=speech_ms,
        ended_by_silence=ended_by_silence,
        onset_block=onset,
        check=check,
        error=err,
    )


def pcm_to_capture_audio(pcm: np.ndarray, wav_start_perf: float) -> tuple[np.ndarray, np.ndarray]:
    audio = pcm.astype(np.float32) / 32768.0
    audio_t = wav_start_perf + np.arange(len(audio), dtype=np.float64) / RATE
    return audio, audio_t


def parse_c2_live_timing(record_dir: Path) -> C2LiveTiming | None:
    path = record_dir / "events.jsonl"
    if not path.is_file():
        return None
    timing = C2LiveTiming(
        sentence_id=None,
        expected_identity="",
        issued_t=None,
        issued_utc="",
        response_start_t=None,
        response_end_t=None,
        c2_result_t=None,
        live_fields={},
    )
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ev = row.get("event")
        if ev == "c2_sentence_issued":
            if timing.sentence_id is None and row.get("sentence_id") is not None:
                timing.sentence_id = int(row["sentence_id"])
            timing.expected_identity = str(row.get("expected_identity") or timing.expected_identity)
            if row.get("utc") and not timing.issued_utc:
                timing.issued_utc = str(row["utc"])
            if row.get("perf_t") is not None and timing.issued_t is None:
                timing.issued_t = float(row["perf_t"])
        if ev == "c2_issued":
            if row.get("sentence_id") is not None and timing.sentence_id is None:
                timing.sentence_id = int(row["sentence_id"])
            if row.get("utc"):
                timing.issued_utc = str(row["utc"])
            if row.get("perf_t") is not None:
                timing.issued_t = float(row["perf_t"])
        if ev == "c2_response_start" and row.get("perf_t") is not None:
            timing.response_start_t = float(row["perf_t"])
        if ev == "c2_response_end" and row.get("perf_t") is not None:
            timing.response_end_t = float(row["perf_t"])
        if ev == "c2_result":
            if row.get("perf_t") is not None:
                timing.c2_result_t = float(row["perf_t"])
            timing.live_fields = dict(row.get("fields") or {})
    if timing.sentence_id is None or timing.response_start_t is None or timing.response_end_t is None:
        return None
    if timing.issued_t is None or timing.c2_result_t is None:
        return None
    return timing


def load_frames_csv(record_dir: Path) -> list[dict[str, str]]:
    timing = record_dir / "frames.csv"
    if not timing.is_file():
        return []
    with timing.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def dedup_consecutive_jpeg_rows(
    rows: list[dict[str, str]],
    frames_dir: Path,
) -> list[dict[str, str]]:
    kept: list[dict[str, str]] = []
    last_bytes: bytes | None = None
    for row in rows:
        idx = int(row["frame_idx"])
        src = frames_dir / f"{idx:06d}.jpg"
        if not src.is_file():
            src = frames_dir / f"{idx:06d}.jpeg"
        if not src.is_file():
            continue
        data = src.read_bytes()
        if data == last_bytes:
            continue
        last_bytes = data
        kept.append(row)
    return kept


def select_c2_frame_rows(
    rows: list[dict[str, str]],
    *,
    sentence_id: int,
    t_min: float,
    t_max: float,
) -> list[dict[str, str]]:
    sid = str(sentence_id)
    out = []
    for row in rows:
        if str(row.get("c2_sentence_id") or "").strip() != sid:
            continue
        pt = float(row["perf_t"])
        if t_min <= pt <= t_max:
            out.append(row)
    out.sort(key=lambda r: float(r["perf_t"]))
    return out


def shadow_accumulate_frames(
    capture: VoiceCapture,
    *,
    frame_rows: list[dict[str, str]],
    frames_dir: Path,
    observe_frame,
    expected_user: str,
    response_open_t: float,
    config=CONFIG,
) -> None:
    last_t = response_open_t
    max_gap = config.max_frame_gap_s
    had_frame = False
    for row in frame_rows:
        captured_t = float(row["perf_t"])
        if captured_t < response_open_t:
            continue
        idx = int(row["frame_idx"])
        path = frames_dir / f"{idx:06d}.jpg"
        if not path.is_file():
            path = frames_dir / f"{idx:06d}.jpeg"
        frame = cv2.imread(str(path))
        if frame is None:
            if had_frame and captured_t - last_t > max_gap:
                capture.face_gap_abort = True
                if not capture.plus_first_fail_reason:
                    capture.plus_first_fail_reason = "face_lost"
                    capture.plus_first_fail_t = captured_t
            continue
        had_frame = True
        observation = observe_frame(frame, captured_t)
        capture.faces.append(observation)
        reason = face_failure(observation, expected_user)
        if reason:
            capture.per_frame_face_fail = reason
            capture.fail_reason = reason
            break
        if last_t > response_open_t and captured_t - last_t > max_gap:
            capture.face_gap_abort = True
            if not capture.plus_first_fail_reason:
                capture.plus_first_fail_reason = "face_lost"
                capture.plus_first_fail_t = captured_t
        last_t = captured_t


def resolve_expected_user(
    expected_identity: str,
    participant: str,
    gallery: dict,
) -> str:
    """Map logged ``expected_identity`` to a current gallery key with voice enrollment."""
    identities = gallery.get("identities") or {}
    expected = (expected_identity or "").strip()
    if expected and voice_centroid(identities.get(expected)) is not None:
        return expected
    aliases = {
        "friend": "ramy",
        "seif": "seif6",
        "ramy": "ramy",
    }
    for key in (expected, aliases.get(participant, ""), aliases.get(expected, ""), participant):
        if key and voice_centroid(identities.get(key)) is not None:
            return str(key)
    return expected or aliases.get(participant, participant)


def sentence_from_id(sentence_id: int) -> Sentence:
    if not 1 <= sentence_id <= len(CHALLENGE_SENTENCES):
        raise ValueError(f"sentence_id {sentence_id} out of range")
    return Sentence(sentence_id, CHALLENGE_SENTENCES[sentence_id - 1])


def live_passed(timing: C2LiveTiming) -> bool:
    fields = timing.live_fields
    if fields.get("c2_passed") is not None:
        return bool(fields.get("c2_passed"))
    if fields.get("c2_decision") == "ACCEPT":
        return True
    return not str(fields.get("c2_fail_reason") or "")


def _verdict_from_result(result) -> tuple[str, str]:
    if result is None:
        return VERDICT_UNKNOWN, ""
    return (VERDICT_ACCEPT if result.passed else VERDICT_DENY, result.fail_reason or "")


def edge_lag_hit(lag_ms: int | None, *, max_lag_ms: int) -> bool:
    if lag_ms is None:
        return False
    return abs(int(lag_ms)) >= max_lag_ms - EDGE_LAG_MARGIN_MS


class OfflineC2Engine:
    """Lazy-loaded models shared across records."""

    def __init__(
        self,
        *,
        pad_backend: str = "hypoc",
        enrollments_path: Path | None = None,
        config: C2Config | None = None,
    ):
        self.pad_backend = pad_backend
        self.enrollments_path = enrollments_path or DEFAULT_LIVE_ENROLLMENTS_PATH
        self.config = config or CONFIG
        self._pipeline: FriendAuthPipeline | None = None
        self._voice = None
        self._hypoc: HypOCWorker | None = None
        self._gallery = None
        self._index = None

    def close(self) -> None:
        if self._hypoc is not None:
            self._hypoc.close()
            self._hypoc = None

    def _ensure(self) -> None:
        if self._pipeline is not None:
            return
        detector = create_scrfd_detector()
        self._pipeline = FriendAuthPipeline(
            detector,
            enrollment_path=self.enrollments_path,
            enable_fasnet=self.pad_backend == "fasnet",
        )
        self._pipeline.warm_up()
        from arcface_identity import ArcFaceIdentity

        self._arcface = ArcFaceIdentity()
        self._arcface.warm_up()
        from c2_voice import VoiceEngine, ASSETS

        engine = VoiceEngine(ASSETS)
        engine.mouth_from_bbox(np.full((192, 192, 3), 127, np.uint8), (16, 16, 176, 176))
        engine.transcribe(np.zeros(8000, np.float32))
        self._voice = engine
        if self.pad_backend == "hypoc":
            self._hypoc = HypOCWorker()
            self._hypoc.warm()
        self._gallery = load_live_enrollments(self.enrollments_path)
        from identity_switch import build_identity_enrollment_index

        self._index = build_identity_enrollment_index(self._gallery, "arcface")

    def analyze_record(
        self,
        record_dir: Path,
        timing: C2LiveTiming,
        *,
        participant: str = "",
    ) -> tuple[dict, OfflineMetrics]:
        self._ensure()
        audio_path = record_dir / "audio.wav"
        row: dict = {k: "" for k in RESULT_FIELDS}
        row["sentence_id"] = str(timing.sentence_id)
        fields = timing.live_fields
        row["live_c2_passed"] = "1" if live_passed(timing) else "0"
        row["live_fail_reason"] = str(fields.get("c2_fail_reason") or "")
        row["live_lip"] = _fmt(fields.get("c2_lipsync_score"))
        row["live_speaker"] = _fmt(fields.get("c2_speaker_score"))
        row["live_wer"] = _fmt(fields.get("c2_wer"))

        if not audio_path.is_file():
            row["error"] = "no_audio"
            row["verdict_b3"] = VERDICT_UNKNOWN
            row["verdict_plus"] = VERDICT_UNKNOWN
            return row, OfflineMetrics()

        try:
            pcm = read_wav_pcm16(audio_path)
        except ValueError as exc:
            row["error"] = str(exc)
            row["verdict_b3"] = VERDICT_UNKNOWN
            row["verdict_plus"] = VERDICT_UNKNOWN
            return row, OfflineMetrics()

        audio_tl = rebuild_audio_timeline(
            pcm,
            logged_start_t=float(timing.response_start_t),
            logged_end_t=float(timing.response_end_t),
            config=self.config,
        )
        row["timeline_check"] = audio_tl.check
        if audio_tl.check != "ok":
            row["error"] = audio_tl.error or "timeline_mismatch"

        response_open_t = audio_tl.wav_start_perf - OPEN_GUARD_S
        if response_open_t <= 0:
            response_open_t = float(timing.issued_t or 0.0)

        audio, audio_t = pcm_to_capture_audio(pcm, audio_tl.wav_start_perf)
        capture = VoiceCapture(
            audio=audio,
            audio_t=audio_t,
            issued_t=float(timing.issued_t),
            issued_utc=timing.issued_utc,
            response_open_t=response_open_t,
            response_start_t=audio_tl.response_start_t,
            response_end_t=audio_tl.response_end_t,
            speech_ms=audio_tl.speech_ms,
            ended_by_silence=audio_tl.ended_by_silence,
            pad_backend=self.pad_backend,
        )
        if timing.response_start_t and timing.response_end_t:
            capture.response_start_utc = str(fields.get("c2_response_start_utc") or "")
            capture.response_end_utc = str(fields.get("c2_response_end_utc") or "")

        if audio_tl.response_start_t < max(capture.issued_t, response_open_t):
            capture.plus_first_fail_reason = capture.plus_first_fail_reason or "response_before_challenge"

        frames_dir = record_dir / "frames"
        all_rows = dedup_consecutive_jpeg_rows(
            select_c2_frame_rows(
                load_frames_csv(record_dir),
                sentence_id=int(timing.sentence_id),
                t_min=response_open_t,
                t_max=float(timing.c2_result_t),
            ),
            frames_dir,
        )
        hypoc_rows: list = []
        hypoc_scope = object()
        assert self._pipeline is not None and self._voice is not None
        verifier = FaceVerifier(
            engine=self._voice,
            detector=self._pipeline.face_detector,
            fasnet=self._pipeline.fasnet,
            facenet=self._pipeline.facenet,
            gallery=self._gallery,
            enrollment_index=self._index,
            pad_backend=self.pad_backend,
            hypoc_worker=self._hypoc,
            hypoc_rows=hypoc_rows,
            hypoc_scope=hypoc_scope,
            identity_backend="arcface",
            arcface=self._arcface,
        )
        verifier.hypoc_sampling = True
        verifier.hypoc_threshold = hypoc_real_min() if self.pad_backend == "hypoc" else None
        capture.hypoc_rows = hypoc_rows
        capture.hypoc_scope = hypoc_scope
        capture.hypoc_worker = self._hypoc
        capture.hypoc_threshold = verifier.hypoc_threshold

        expected = resolve_expected_user(timing.expected_identity, participant, self._gallery or {})
        shadow_accumulate_frames(
            capture,
            frame_rows=all_rows,
            frames_dir=frames_dir,
            observe_frame=verifier,
            expected_user=expected,
            response_open_t=response_open_t,
            config=self.config,
        )
        verifier.hypoc_sampling = False
        if self._hypoc is not None:
            self._hypoc.finish(hypoc_scope)
        row["n_frames"] = str(len(capture.faces))

        sentence = sentence_from_id(int(timing.sentence_id))
        if row["error"] and audio_tl.check != "ok":
            row["verdict_b3"] = VERDICT_UNKNOWN
            row["verdict_plus"] = VERDICT_UNKNOWN
            return row, OfflineMetrics()

        plus_res, _ = analyze_response(
            capture,
            sentence=sentence,
            expected_user=expected,
            gallery=self._gallery,
            engine=self._voice,
            config=self.config,
            rules_mode="plus",
        )
        if plus_res.passed and capture.plus_first_fail_reason:
            plus_res = replace(plus_res, passed=False, fail_reason=capture.plus_first_fail_reason)

        b3_res, _ = analyze_response(
            capture,
            sentence=sentence,
            expected_user=expected,
            gallery=self._gallery,
            engine=self._voice,
            config=self.config,
            rules_mode="baseline",
        )

        row["verdict_b3"], row["verdict_b3_reason"] = _verdict_from_result(b3_res)
        row["verdict_plus"], row["verdict_plus_reason"] = _verdict_from_result(plus_res)
        row["plus_first_fail_reason"] = capture.plus_first_fail_reason or ""
        row["wer"] = _fmt(plus_res.wer)
        row["word_errors"] = _fmt(plus_res.word_errors)
        row["speaker_score"] = _fmt(plus_res.speaker_score)
        row["lipsync_score"] = _fmt(plus_res.lipsync_score)
        row["lipsync_lag_ms"] = _fmt(plus_res.lipsync_lag_ms)
        if capture.response_start_t is not None:
            row["onset_from_open_s"] = f"{float(capture.response_start_t) - response_open_t:.3f}"
        metrics = OfflineMetrics(
            asr_text=str(plus_res.asr_text or ""),
            wer=plus_res.wer,
            word_errors=plus_res.word_errors,
            speaker_score=plus_res.speaker_score,
            lipsync_score=plus_res.lipsync_score,
            lipsync_lag_ms=plus_res.lipsync_lag_ms,
        )
        return row, metrics


def _fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return str(value)


def result_row_shell(
    attempt: AttemptRef,
    *,
    scenario: str,
    attack: str,
    participant: str,
) -> dict[str, str]:
    label = f"{scenario}/{attack}"
    return {k: "" for k in RESULT_FIELDS} | {
        "attempt_id": attempt.attempt_id,
        "day": attempt.day or infer_day(attempt.record_dir, attempt.meta),
        "participant": participant,
        "scenario_label": scenario,
        "attack_type": attack,
        "label": label,
    }


def write_results(path: Path, rows: list[dict[str, str]], *, fieldnames: tuple[str, ...] | None = None) -> None:
    cols = fieldnames or RESULT_FIELDS
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


AGREEMENT_FIELDS = (
    "attempt_id",
    "label",
    "live_passed",
    "live_fail_reason",
    "offline_mode",
    "offline_verdict",
    "offline_reason",
    "agree",
    "speaker_live",
    "speaker_off",
    "wer_live",
    "wer_off",
    "lip_live",
    "lip_off",
    "lip_lag_off",
    "pad_backend",
)


def offline_summary(results: list[dict[str, str]]) -> list[dict[str, str]]:
    adapted = []
    for row in results:
        adapted.append(
            {
                "label": row["label"],
                "mode": "voice_only",
                "attack_type": row["attack_type"],
                "error": row.get("error") or "",
                "verdict_b2": "",
                "verdict_b3": row.get("verdict_b3") or "",
                "verdict_b3_reason": row.get("verdict_b3_reason") or "",
                "verdict_plus": row.get("verdict_plus") or "",
                "verdict_plus_reason": row.get("verdict_plus_reason") or "",
            }
        )
    return summary_rows(adapted)


def validate_genuine_passed(
    engine: OfflineC2Engine,
    attempts: list[AttemptRef],
    corrections: dict,
    *,
    speaker_tol: float = 0.02,
    lip_tol: float = 0.05,
) -> list[dict]:
    verify_robot_mic_frames_clock()
    rows = []
    for ref in attempts:
        timing = parse_c2_live_timing(ref.record_dir)
        if timing is None:
            continue
        _scen, atk, participant = corrected_labels(ref.meta, ref.attempt_id, corrections)
        if atk not in ("", "none") or not live_passed(timing):
            continue
        out, metrics = engine.analyze_record(ref.record_dir, timing, participant=participant)
        live_fields = timing.live_fields
        live_asr = str(live_fields.get("c2_asr_text") or "")
        live_sp = live_fields.get("c2_speaker_score")
        live_lip = live_fields.get("c2_lipsync_score")
        sp_ok = (
            live_sp is not None
            and metrics.speaker_score is not None
            and abs(float(live_sp) - float(metrics.speaker_score)) <= speaker_tol
        )
        lip_ok = (
            live_lip is not None
            and metrics.lipsync_score is not None
            and abs(float(live_lip) - float(metrics.lipsync_score)) <= lip_tol
        )
        rows.append(
            {
                "attempt_id": ref.attempt_id,
                "asr_live": live_asr,
                "asr_offline": metrics.asr_text,
                "asr_match": live_asr.strip() == metrics.asr_text.strip(),
                "word_errors": metrics.word_errors,
                "speaker_live": live_sp,
                "speaker_off": metrics.speaker_score,
                "speaker_ok": sp_ok,
                "lip_live": live_lip,
                "lip_off": metrics.lipsync_score,
                "lip_ok": lip_ok,
                "timeline": out.get("timeline_check"),
                "error": out.get("error"),
                "n_frames": out.get("n_frames"),
            }
        )
    return rows


def count_edge_lags(attempts: list[AttemptRef], engine_rows: list[dict], *, max_lag_ms: int) -> tuple[int, int]:
    live_n = 0
    off_n = 0
    by_id = {r["attempt_id"]: r for r in engine_rows}
    for ref in attempts:
        timing = parse_c2_live_timing(ref.record_dir)
        if timing is None:
            continue
        fields = timing.live_fields
        if edge_lag_hit(_int_or_none(fields.get("c2_lipsync_lag_ms")), max_lag_ms=max_lag_ms):
            live_n += 1
        row = by_id.get(ref.attempt_id)
        if row and edge_lag_hit(_int_or_none(row.get("lipsync_lag_ms")), max_lag_ms=max_lag_ms):
            off_n += 1
    return live_n, off_n


def _int_or_none(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _live_passed_from_row(row: dict[str, str]) -> bool | None:
    raw = row.get("live_c2_passed")
    if raw == "1":
        return True
    if raw == "0":
        return False
    return None


def _offline_plus_passed(row: dict[str, str]) -> bool | None:
    v = row.get("verdict_plus")
    if v == VERDICT_ACCEPT:
        return True
    if v == VERDICT_DENY:
        return False
    return None


def build_agreement_rows(results: list[dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for r in results:
        if r.get("error") == "no_c2":
            continue
        live = _live_passed_from_row(r)
        off = _offline_plus_passed(r)
        if live is None or off is None:
            agree = "skip"
        else:
            agree = "yes" if live == off else "no"
        rows.append(
            {
                "attempt_id": r.get("attempt_id", ""),
                "label": r.get("label", ""),
                "live_passed": "1" if live else "0" if live is not None else "",
                "live_fail_reason": r.get("live_fail_reason", ""),
                "offline_mode": "plus",
                "offline_verdict": r.get("verdict_plus", ""),
                "offline_reason": r.get("verdict_plus_reason", ""),
                "agree": agree,
                "speaker_live": r.get("live_speaker", ""),
                "speaker_off": r.get("speaker_score", ""),
                "wer_live": r.get("live_wer", ""),
                "wer_off": r.get("wer", ""),
                "lip_live": r.get("live_lip", ""),
                "lip_off": r.get("lipsync_score", ""),
                "lip_lag_off": r.get("lipsync_lag_ms", ""),
                "pad_backend": r.get("pad_backend", "") if "pad_backend" in r else "",
            }
        )
    return rows


def print_agreement_report(results: list[dict[str, str]], *, config_name: str) -> tuple[int, int, int]:
    agree_rows = build_agreement_rows(results)
    compared = [r for r in agree_rows if r["agree"] in ("yes", "no")]
    n_agree = sum(1 for r in compared if r["agree"] == "yes")
    n_disagree = sum(1 for r in compared if r["agree"] == "no")
    print(f"[agreement] config={config_name} compared={len(compared)} agree={n_agree} disagree={n_disagree}")
    print(
        "attempt_id | label | live_pass | live_reason | offline_verdict | offline_reason | agree "
        "| sp_live sp_off | wer_live wer_off | lip_live lip_off lag_off"
    )
    for r in agree_rows:
        print(
            f"{r['attempt_id'][:12]} | {r['label'][:24]} | {r['live_passed']} | {r['live_fail_reason']} | "
            f"{r['offline_verdict']} | {r['offline_reason']} | {r['agree']} | "
            f"{r['speaker_live']} {r['speaker_off']} | {r['wer_live']} {r['wer_off']} | "
            f"{r['lip_live']} {r['lip_off']} {r['lip_lag_off']}",
            flush=True,
        )
    disagreements = [r for r in compared if r["agree"] == "no"]
    if disagreements:
        print(f"[agreement] disagreements ({len(disagreements)}):", flush=True)
        for r in disagreements:
            print(
                f"  {r['attempt_id']} {r['label']}: live={r['live_passed']} ({r['live_fail_reason']}) "
                f"offline={r['offline_verdict']} ({r['offline_reason']}) "
                f"speaker {r['speaker_live']}/{r['speaker_off']} wer {r['wer_live']}/{r['wer_off']} "
                f"lip {r['lip_live']}/{r['lip_off']} lag_ms={r['lip_lag_off']}",
                flush=True,
            )
    return n_agree, n_disagree, len(compared)


def run_batch(
    attempts: list[AttemptRef],
    corrections: dict,
    engine: OfflineC2Engine,
) -> list[dict[str, str]]:
    verify_robot_mic_frames_clock()
    results: list[dict[str, str]] = []
    for ref in attempts:
        scenario, attack, participant = corrected_labels(ref.meta, ref.attempt_id, corrections)
        shell = result_row_shell(ref, scenario=scenario, attack=attack, participant=participant)
        timing = parse_c2_live_timing(ref.record_dir)
        if timing is None:
            shell["error"] = "no_c2"
            shell["verdict_b3"] = VERDICT_UNKNOWN
            shell["verdict_plus"] = VERDICT_UNKNOWN
            results.append(shell)
            continue
        if not timing.expected_identity:
            shell["error"] = "no_expected_identity"
            shell["verdict_b3"] = VERDICT_UNKNOWN
            shell["verdict_plus"] = VERDICT_UNKNOWN
            results.append(shell)
            continue
        row, _metrics = engine.analyze_record(ref.record_dir, timing, participant=participant)
        for key, val in row.items():
            if val not in (None, ""):
                shell[key] = str(val)
        results.append(shell)
        print(
            f"[offline-c2] {ref.attempt_id[:8]}… b3={shell['verdict_b3']} "
            f"plus={shell['verdict_plus']} err={shell.get('error') or '-'}",
            flush=True,
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records",
        nargs="*",
        type=Path,
        default=[
            Path(__file__).resolve().parent.parent / "robot_eval_20261207" / "records",
            Path(__file__).resolve().parent.parent / "robot_eval_20261209" / "records",
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "replay_results_20261211" / "s3_offline",
    )
    parser.add_argument("--pad-backend", choices=("hypoc", "fasnet"), default=None)
    parser.add_argument(
        "--config",
        choices=C2_CONFIG_CHOICES,
        default="default",
        help="C2 threshold preset (live-day: speaker>=0.65, exact transcript via word_errors==0)",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--label-corrections",
        type=Path,
        nargs="+",
        default=[
            Path(__file__).resolve().parent.parent / "robot_eval_20261209" / "label_corrections.txt",
            Path(__file__).resolve().parent.parent / "robot_eval_20261207" / "label_corrections.txt",
        ],
    )
    args = parser.parse_args(argv)
    corrections: dict = {}
    for path in args.label_corrections:
        corrections.update(parse_label_corrections(path.expanduser().resolve()))
    mode_filter = {"voice_only", "random_voice"}
    attempts = collect_attempts(
        [p.expanduser().resolve() for p in args.records],
        mode_filter=mode_filter,
        only_prefixes=(),
    )
    validate_correction_keys(attempts, corrections)
    if args.limit > 0:
        attempts = attempts[: args.limit]
    pad_backend = select_pad_backend(args.pad_backend)
    c2_config = resolve_c2_config(args.config)
    if args.config != "default":
        print(
            f"[offline-c2] config={args.config} speaker_cosine_min={c2_config.speaker_cosine_min} "
            f"challenge_max_word_errors={c2_config.challenge_max_word_errors} "
            f"lip_correlation_min={c2_config.lip_correlation_min} pad_backend={pad_backend}",
            flush=True,
        )
    engine = OfflineC2Engine(pad_backend=pad_backend, config=c2_config)
    try:
        if args.validate_only:
            val = validate_genuine_passed(engine, attempts, corrections)
            fails = [
                r
                for r in val
                if not r["asr_match"] or not r["speaker_ok"] or not r["lip_ok"] or r.get("error")
            ]
            print(f"validation_records={len(val)} failures={len(fails)}", flush=True)
            for r in val:
                print(
                    f"  {r['attempt_id'][:8]} asr={r['asr_match']} sp={r['speaker_ok']} "
                    f"lip={r['lip_ok']} timeline={r['timeline']} err={r.get('error') or '-'} "
                    f"live_lip={r['lip_live']} off_lip={r['lip_off']}",
                    flush=True,
                )
            return 1 if fails else 0
        out_dir = args.output_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        val = validate_genuine_passed(engine, attempts, corrections)
        fails = [r for r in val if not r["asr_match"] or not r["speaker_ok"] or not r["lip_ok"]]
        print(f"[validate] genuine_passed={len(val)} metric_failures={len(fails)}", flush=True)
        results = run_batch(attempts, corrections, engine)
        write_results(out_dir / "results.csv", results)
        write_summary(out_dir / "summary.csv", offline_summary(results))
        live_edge, off_edge = count_edge_lags(attempts, results, max_lag_ms=c2_config.max_lip_lag_ms)
        print(
            f"edge_lag>={c2_config.max_lip_lag_ms - EDGE_LAG_MARGIN_MS}ms "
            f"live={live_edge} offline={off_edge}",
            flush=True,
        )
        for row in results:
            row["pad_backend"] = pad_backend
        write_results(out_dir / "agreement.csv", build_agreement_rows(results), fieldnames=AGREEMENT_FIELDS)
        print_agreement_report(results, config_name=args.config)
        flagged = [r for r in results if r.get("error") or r.get("timeline_check") != "ok"]
        print(f"flagged_records={len(flagged)}", flush=True)
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    sys.exit(main())