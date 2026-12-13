# VIGIL local research threat model

The local research runner implements S1 passive, S2 random C1 cascade, and S3
random C1 plus voice C2 cascade. Production `live_friend_auth` is unchanged.
The laptop, local models, gallery filesystem and enrollment operator are
trusted. Camera/microphone inputs are not cryptographically bound to sensors.

## Systems and unchanged face operating points

| Mode | Confident REAL + MATCH | Initial uncertainty | Post-C1 uncertainty |
|---|---|---|---|
| S1 `passive` | ACCEPT, no challenge | DENY | Not reached |
| S2 `random` | Random LEFT/RIGHT C1 | Random LEFT/RIGHT C1 | DENY `post_c1_still_uncertain` |
| S3 `random_voice` | Random LEFT/RIGHT C1 | Random LEFT/RIGHT C1 | Voice C2 |

The passive window can reject S2/S3 sessions. Every S2/S3 session that
continues to an acceptance path must complete C1.

The [full Zalo evaluation](../attempt_logs/zalo_eval_20261119_223458_583966/summary.txt)
classified 144 of 570 attacks as PAD REAL at 0.99 (25.26% APCER). The sweep
still measured 20.00% APCER at 0.995. These phone-selfie clips measured PAD
only. Laptop-camera performance and end-to-end identity/C1 outcomes remain
unverified by this evaluation.

SPOOF, UNKNOWN, C1 failure and unusable identity evidence do not bypass into
C2. Fresh post-C1 confident evidence accepts only for the same expected person.
Legacy `fixed` keeps its always-C1 and post-C1 fusion behavior.

The existing authentication rules remain PAD REAL >=0.99, SPOOF mass >=0.85,
L2 <7.0 MATCH, [7.0,9.0) UNCERTAIN and >=9.0 UNKNOWN. Face enrollment retains
its per-frame PAD REAL gate of 0.95. No such threshold was changed by C2.

## C2 defenses and their limits

- **Wrong words/order:** WER must be zero after English normalization. Thirty
  random everyday sentences are separate from six enrollment sentences.
  `secrets.SystemRandom` selects without a session repeat or immediate repeat
  for the same user within the running process.
- **Another reader:** WeSpeaker cosine is compared to the voice centroid of
  the identity claimed by the face before C1. Best other enrolled voice is a
  diagnostic; it never replaces the claim.
- **Face replacement/loss:** Every consumed C2 frame requires exactly one face,
  usable PAD/FaceNet evidence, PAD not SPOOF, identity below UNKNOWN and the
  same expected enrolled identity. Checks continue during TTS and analysis.
  Errors, missing evidence and camera gaps fail closed.
- **Laptop voice contamination:** The sentence is shown and spoken using the
  existing laptop TTS. The microphone opens only after playback completes.
  Speech before that window is not monitored. Stale ADC timestamps before the
  response window are rejected; unrecorded early speech cannot be detected.
- **Missing voice:** If S3 needs C2, an old face-only entry produces
  CHALLENGE2_UNAVAILABLE status and terminal DENY `no_voice_enrollment`.
  Confident passive evidence can still skip challenges for that entry.
- **Photo/replay plus reader:** PAD, expected-speaker verification and mouth
  motion are experimental defenses. Lip/RMS correlation is only an alignment
  heuristic. It does **not** prove the visible face produced the audio or
  establish replay resistance. Short signals and max-lag search can produce
  chance correlation. Actual attack separation is unverified until measured.
- **Stale responses:** C1/C2 results bind the current attempt session. A
  cancellation/reset cannot authorize a later attempt.

## Operating points and exclusions

`C2Config` centralizes the research values: exact challenge WER 0; claimed
speaker cosine >=0.65; lip correlation >=0.35 within +/-300 ms; VAD speech
>=1.5 s; recording <=8 s and end silence 0.8 s. All are explicitly
`OPERATING_POINT_NOT_CALIBRATED`.

Voice cloning combined with deepfake video is out of scope. Moving prints,
high-quality replay, virtual cameras and injected audio remain meaningful
threats. Local gallery/model/log poisoning and OS compromise are outside the
trusted-host boundary. Robot HTTP/voice is an adjacent demo interface, not a
trust anchor. No production FAR, certified APCER/BPCER, ISO compliance or
spoof immunity is claimed.

Audio ADC time and host camera-read estimates share a monotonic clock;
hardware latency is uncalibrated. The existing latest-frame reader drops
backlog: unconsumed physical camera exposures are not checked or claimed as
evidence. Low frame rate can fail lip/coverage checks.

## Data and study labels

Face and voice enrollment are saved together in the same identity record
only after both succeed. Existing entries are loaded unchanged. Attempt CSV,
session JSONL and telemetry contain C2 scores/text/timings/check flags and
reason codes, not raw audio, images or speaker embeddings. Raw calibration
media are a separate local corpus. `photo_live_reader` and `replay_voice` are
ground-truth attack labels only; labels never determine authentication.

Owning code: `research_e2e_decision.py`, `live_research_e2e_auth.py`,
`c2_voice.py`, `c2_voice_runtime.py`, `live_enrollment.py`,
`attempt_logger.py`, `session_research_log.py`, `evaluate_sessions.py`.
