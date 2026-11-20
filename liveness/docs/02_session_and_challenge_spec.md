# Research session and challenge specification

## Session and C1 contract

The comparison modes are `passive`, `random`, and `random_voice`. Legacy
`fixed`, `challenge` and `active` remain available. Fixed keeps its prior
always-C1/fusion policy. The passive window can reject in S2/S3.
`apply_random_cascade_route` requires C1 for every session that continues
to an acceptance path and removes post-C1 fusion ACCEPT. The existing C1 LEFT/RIGHT steps, gesture timings, recentering,
continuity gates and PAD/FaceNet inference paths are reused.

```text
passive:      REAL + MATCH -> ACCEPT; all other completed routes -> DENY
random:       confident or uncertain -> random C1
              C1 fail -> DENY; C1 pass -> recenter -> fresh window
              confident + same user -> ACCEPT; still uncertain -> DENY
random_voice: same cascade, except remaining post-C1 uncertainty -> C2
              C2 pass -> ACCEPT; C2 fail/unavailable -> DENY
```

SPOOF and UNKNOWN deny. Existing invalid-evidence retries/recenters remain
fail closed. They are not C2 triggers. The expected enrolled identity is bound
before C1; it cannot change for post-C1 ACCEPT or C2. Each reset creates a new
session UUID and clears C2 fields and used sentence IDs. Existing terminal
log flush behavior on reset/shutdown is preserved.

The [full Zalo evaluation](../attempt_logs/zalo_eval_20261119_223458_583966/summary.txt)
classified 144 of 570 attacks as PAD REAL at 0.99 (25.26% APCER). The sweep
still measured 20.00% APCER at 0.995. These phone-selfie clips measured PAD
only. Laptop-camera performance and end-to-end identity/C1 outcomes remain
unverified by this evaluation.

## C2 states, capture and checks

AWAITING_CHALLENGE2 enters CHALLENGE2_RUNNING. The chosen English sentence is
shown and spoken using existing laptop TTS. Face checks continue while TTS
plays; the mic is closed. After playback completes, a fresh camera sequence
barrier is established, then 16 kHz mono PCM16 recording begins. WebRTC VAD
uses 30 ms frames; stop after 0.8 s silence following speech or about 8 s max.
No speech, timeout, overflow/clock gaps, missing camera frames or cancellation
deny. There is one C2 attempt without retry.

After recording, "Checking voice..." is displayed. ASR and speaker inference
run concurrently while face checks continue. A final same-person face check
can veto the result. The existing final ACCEPT/DENY voice phrases are reused.
The existing explicit `--no-tts` operator flag also suppresses C2 playback;
in that visual-only configuration the mic opens after the sentence is shown.

| Check | Requirement |
|---|---|
| Sentence | 30 distinct everyday English sentences, 7-12 words; separate six enrollment sentences |
| Selection | `secrets.SystemRandom`; no session repeat or immediate user repeat within the process |
| Words | Lowercase/punctuation/number normalization; word-level WER ==0; order matters |
| Speaker | WeSpeaker cosine >=0.65 against the claimed face user's stored centroid |
| Other voice | Best other valid enrolled speaker and cosine logged, never used to replace the claim |
| Lip alignment | Mouth-opening/audio-RMS correlation >=0.35, best lag within +/-300 ms |
| Face | Exactly one consumed face; usable PAD not SPOOF; FaceNet below UNKNOWN and same expected identity |

`C2Config` is marked OPERATING_POINT_NOT_CALIBRATED. Existing face thresholds
remain PAD 0.99/0.85 and L2 7.0/9.0. Audio ADC and host camera times share a
monotonic clock, with uncalibrated camera hardware latency.

Models are local small.en ASR (CUDA int8_float16 when available), WeSpeaker
ResNet34 ONNX with Kaldi-compatible features and no Torch, and InsightFace
2d106det. Mouth opening uses inner lip points 62/60 divided by corner distance
52/61. CPU ONNX Runtime is reused. Model initialization is outside timed
post-recording analysis. CLI controls are `--c2-assets`, `--c2-device`,
`--c2-asr-model`, and `--c2-mic`.

## Voice enrollment in the E flow

The existing face capture runs first: 15 frontal embeddings and the existing
left/right phases in non-passive modes. Voice enrollment then displays/speaks
each of six sentences. Each valid utterance requires VAD speech >=1.5 s,
WER <=0.20 and expected-person face continuity. Each sentence has up to two
retries; at least five distinct sentences must be valid. Device/model failure
or cancellation aborts the enrollment.

Only after success is the combined face/voice entry saved. No new face-only
partial entry is saved on voice failure. Voice fields are `voice_centroid`,
`voice_embeddings`, `voice_valid_utterances`, `voice_quality`, `voice_model`,
and `voice_threshold_status`. Per-utterance quality includes sentence, retry,
speech duration, capture duration, WER and failure reason. Existing face-only
users are not migrated or written automatically; they fail only if C2 is
needed. The existing operator clear/re-enroll flow remains available.

## Results and logs

Pass reason: `challenge2_passed`. Failure codes include `wrong_words`,
`wrong_speaker`, `no_lip_sync`, `no_speech`, `timeout`, `multiple_faces`,
`face_lost`, `pad_spoof`, `identity_mismatch`, `face_evidence_unavailable`,
`response_before_challenge`, `audio_error`, `capture_error`, `analysis_error`,
`analysis_timeout`, `cancelled`, and `stale_challenge_response`.
`no_voice_enrollment`, `models_unavailable` and `tts_unavailable` produce
CHALLENGE2_UNAVAILABLE status and terminal DENY.

C2 fields propagate to attempt CSV, session JSONL and telemetry: sentence ID/
text, issued/response UTC times, ASR text, WER, claimed speaker cosine, best
other user/cosine, lip correlation/lag, VAD speech ms, PAD/L2 medians, check
booleans, availability, decision, failure reason, error and threshold status.
`c2_timings_ms` includes TTS, capture, ASR, speaker frontend/ONNX, lip arithmetic,
analysis total, after-speech latency, per-frame means and total interaction.
Separate C1/C2 trigger lists record PAD and identity uncertainty. When a
confident initial window forces C1 in S2/S3, the C1 trigger list records
`cascade_c1_required_passive_cannot_accept`.
Raw audio/images/voice embeddings are not authentication log fields. Existing
CSV header compatibility logic rotates incompatible old files safely.

Lip/RMS alignment does not prove visible audio origin. Voice cloning plus
deepfake video is out of scope. Thresholds are uncalibrated. Tests/public
fixtures do not replace live participant or attack validation.
