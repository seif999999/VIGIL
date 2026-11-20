# Three-system research evaluation plan

## Protocol and labels

`run_protocol.py` runs passive -> random -> random_voice with the configured
attempt count per mode. Fixed remains separately available with its old
behavior. Set participant counts, attempts per cell and a consistent device/
lighting/distance/occlusion codebook before reportable data collection.
Repeated attempts within a participant/device are correlated observations.

Existing attack labels are retained. New labels `photo_live_reader` and
`replay_voice` mean a face presentation plus another live reader, and recorded
enrolled voice playback plus a face presentation. These are operator-supplied
ground truth and never routing inputs. Both are presentation attack groups.

In S2 and S3, the passive window can reject a session. Every session that
continues to an acceptance path must complete C1. In S3, C2 only runs when
the post-C1 window remains uncertain. The evaluator counts C1 trigger reasons
per mode across completed and incomplete sessions, including
`cascade_c1_required_passive_cannot_accept` for confident initial windows.

The [full Zalo evaluation](../attempt_logs/zalo_eval_20261119_223458_583966/summary.txt)
classified 144 of 570 attacks as PAD REAL at 0.99 (25.26% APCER). The sweep
still measured 20.00% APCER at 0.995. These phone-selfie clips measured PAD
only. Laptop-camera performance and end-to-end identity/C1 outcomes remain
unverified by this evaluation.

## Real participant calibration

From liveness in PowerShell, with Seif and at least two friends actually
present for their respective recordings:

```powershell
$env:PYTHONIOENCODING='utf-8'; & .\.venv_auth\Scripts\python.exe .\calibrate_c2_voice.py record --corpus .\c2_spike_recordings --people seif friend1 friend2 --camera 0 --mic 1
$env:PYTHONIOENCODING='utf-8'; & .\.venv_auth\Scripts\python.exe .\calibrate_c2_voice.py calibrate --corpus .\c2_spike_recordings --claimed-user seif --device cuda --out .\c2_spike_recordings\calibration.json
```

Use **voice** to read the displayed sentence once at normal volume. Enter only
begins each recording. Each person records six enrollment and six held-out
challenge sentences. The first enrollment input is exactly "My voice is my
password for this system." The first challenge input is exactly "The morning
train was late because of the heavy rain." Later exact inputs are displayed.
Choose another explicit device index if needed; list microphones with
`c2_spike.py --out .\c2_spike_recordings devices`.

Expected output: local WAV/AVI/timestamp JSON, then per-utterance WER, speech
duration, speaker scores, best other voice, lip correlation/lag and timings.
The claimed user and >=2 friends each need >=5 valid distinct enrollment
sentences and held-out challenge recordings. Missing data fails explicitly;
the tool never generates/substitutes participant recordings.

Speaker comparisons use held-out Seif and friend challenges against Seif's
enrollment centroid; enrollment samples never score against their own
centroid. Lip negatives shift the same utterance +/-700 ms and another
utterance +700 ms without circular wrapping. Counts and missingness are
reported. A suggested midpoint is provided only for non-overlapping observed
ranges; overlap gives no separating threshold. Suggestions remain
OPERATING_POINT_NOT_CALIBRATED. The config and real gallery are never edited.

## Performance

Run `benchmark_c2_voice.py` without other evaluation/test jobs. It uses three
3-5 second excerpts from OpenAI Whisper's public JFK fixture, literal known
transcripts and nine repeated runs. ASR and speaker run concurrently. The
report records actual device/compute type, WER, component times and total
analysis. A bundled public portrait measures face/landmark inference; synthetic
mouth motion measures lip arithmetic only. None of this is participant
biometric calibration or evidence of live attack separation.

The analysis target is <=3 s after recording. VAD endpointing adds 0.8 s of
silence and live face work adds latency; inspect actual after_speech_to_result
in protocol logs. Startup is outside timed analysis. Public-fixture timing
does not establish timing for all accents, utterances or GPU workloads.

## Manual validation

| Input/action | Method | Expected outcome |
|---|---|---|
| Enrolled user, confident passive window | Stand facing camera | S1 ACCEPTs immediately. S2/S3 require C1 and accept after a confident same-person post-C1 window |
| Correct randomized LEFT/RIGHT | Physical head gesture | Fresh window; S2 remaining uncertainty DENY, S3 remaining uncertainty C2 |
| Exact displayed C2 sentence | Voice after TTS ends | ACCEPT only if all C2 checks pass |
| "I am saying different words on purpose." | Voice during response window | DENY wrong_words |
| Remain silent | No voice for full window | DENY no_speech or timeout according to captured speech |
| Friend reads the exact displayed sentence | Voice; claimed face remains Seif | Measure speaker score and decision; do not assume attack separation |
| Remove/cover face | Physical action during C2 | DENY face_lost |
| Second person enters frame | Physical action during C2 | DENY multiple_faces |
| Swap face during Checking voice... | Physical action | DENY identity_mismatch or face_evidence_unavailable |
| Face-only old gallery user reaches C2 | No voice enrollment | DENY no_voice_enrollment, CHALLENGE2_UNAVAILABLE status |
| R or Escape during C2 | Keyboard | Cancelled response cannot ACCEPT |
| Photo/live reader and recorded-voice replay | Actual labeled attack | Report the observed decision, not an assumed guarantee of rejection |

Ordinary correct-sentence tests use the exact sentence displayed because it
is randomized. Unit tests separately inject deterministic sentences, synthetic
audio/frame observations, face changes and failure gates. All test writes use
temporary locations; the verification harness blocks writes to real
attempt_logs/ and data/identity_calibration/.

## Aggregation and limits

`evaluate_sessions.py` retains per-mode presentation APCER, maximum-type APCER,
bona fide BPCER, ACER, unenrolled impostor accept rate, completion, timing,
retries and reasons. INCOMPLETE rows are excluded from outcome-rate
denominators and counted separately. Existing Wilson rate intervals and
averaged ACER endpoint bounds are retained; these are not certified rates.

C2 summaries add trigger count, pass rate, failure histogram, WER/speaker/lip/
face/speech means and recorded timing means. Valid scores from failed attempts
remain in summaries. Inspect participant-level distributions, counts and
missingness alongside means.

Distinguish code tests, public performance fixtures, actual participant
calibration and actual attacks in every report. Mark missing evidence
unverified. Lip/RMS correlation is an alignment heuristic and does not prove
the visible face produced the audio. Voice cloning plus deepfake video is out
of scope; thresholds are uncalibrated. No ISO compliance or spoof immunity is
claimed.
