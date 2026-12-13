# Digital injection input (research runner)

Video-only opt-in input. Webcam and robot capture selection, authentication
thresholds, models and challenge routing retain their existing defaults.

## Input and flags

- `--camera "file:<path>"`: MP4/MOV/AVI, or a directory of JPEGs sorted by filename.
  Playback starts on the first read, after model warm-up. Video uses its FPS;
  unavailable/invalid FPS falls back to 15. No catch-up bursts after slow reads.
- JPEG folders use 15 FPS unless `frames.csv` exists in the folder or its parent.
  Recorder CSVs use `frame_idx` and `perf_t`, matching numeric JPEG stems to frame
  indices. Missing/dropped JPEGs preserve the gap between retained timestamps.
  Malformed or incomplete timing is rejected rather than silently changing time.
- `--file-loop`: rewind at EOF, maintaining pacing, instead of ending the input.
- Without looping, the reader holds the last image for two seconds after its
  frame interval. The held image retains its sequence and is not fresh PAD
  evidence. Then EOF ends the session. A decision already reached is preserved;
  an unfinished attempt logs `INCOMPLETE` with reason `input_end_of_stream`.
- `input_source` is written into session JSONL and recording `meta.json`.
- Use `--label SCREEN` and one of `inject_genuine_replay`, `inject_deepfake`,
  `inject_faceswap`, `inject_lipsync` for attack ground truth. These are separate
  `injection_accept_rate` metrics with Wilson intervals, excluded from APCER,
  ACER and the existing presentation/impostor attack pool. INCOMPLETE rows are
  excluded from acceptance denominators and included in completion reporting.

C2 audio injection is opt-in in `voice_only` / `random_voice` authentication:

- `--c2-audio-file C:\clips\reply.wav` replaces microphone capture (WAV/MP4).
- `--c2-audio-dir C:\clips\sentences` selects `<sentence_id>.wav`, then `.mp4`.
- `--c2-audio-fallback C:\clips\fallback.wav` supplies an unmatched sentence.
  Without a match or fallback the attempt fails with `inject_audio_missing`.

PyAV decodes to mono 16 kHz PCM16. The file recorder begins at the C2 sentence's
issue timestamp, buffers across instruction TTS, and uses the existing VAD and
C2 verification path. Audio is never shifted to response-open time. Audio/video
files do not gain automatic lip synchronization: their content/timing must match;
all face, lip, speaker and word checks still apply. `--no-tts` avoids consuming
injected speech during instructions. Enrollment keeps its normal capture source.

`audio_input_source` records the configuration and selected file in session JSONL
and recording `meta.json`; `input_source` continues to identify the camera source.
No audio fields are added when injection is disabled. The batch helper passes all
three audio flags through, for example:

```powershell
.venv_auth/Scripts/python.exe -B inject_batch.py C:\clips --mode voice_only --c2-audio-dir C:\sentence_audio --attack-type inject_lipsync --attempt-log-dir injection_logs
```

## One command per runner mode

Run from `liveness/`. Replace `C:\clips\attack.mp4` with your input. This common
argument array disables TTS, labels the injection, and exits after one attempt.
The existing OpenCV window opens and exits automatically; there is no new UI.

```powershell
$injectArgs = @('-B', 'live_research_e2e_auth.py', '--camera', 'file:C:\clips\attack.mp4', '--label', 'SCREEN', '--attack-type', 'inject_deepfake', '--max-attempts', '1', '--no-tts', '--attempt-log-dir', 'injection_logs')
.venv_auth/Scripts/python.exe @injectArgs --mode passive
.venv_auth/Scripts/python.exe @injectArgs --mode fixed
.venv_auth/Scripts/python.exe @injectArgs --mode random
.venv_auth/Scripts/python.exe @injectArgs --mode random_voice
.venv_auth/Scripts/python.exe @injectArgs --mode voice_only
.venv_auth/Scripts/python.exe @injectArgs --mode challenge
.venv_auth/Scripts/python.exe @injectArgs --mode active
```

`active` is the runner's existing alias for `challenge`. Voice modes above inject
video only. Challenge modes require clips long enough for their existing
challenge/recenter/fresh-PAD stages; EOF before completion is INCOMPLETE.

JPEG folder with looping (quit manually or use the existing attempt limit):

```powershell
.venv_auth/Scripts/python.exe -B live_research_e2e_auth.py --camera "file:C:\recordings\session\frames" --file-loop --mode passive --label SCREEN --attack-type inject_genuine_replay --max-attempts 1 --no-tts
```

## Batch helper

```powershell
.venv_auth/Scripts/python.exe -B inject_batch.py C:\clips --mode passive --label SCREEN --attack-type inject_deepfake --attempt-log-dir injection_logs --record-dir injection_records
```

Supply multiple video paths or folders as positional arguments. Folders are
nonrecursive; MP4/MOV/AVI files are sorted by name. Each input gets a fresh runner
process, `--max-attempts 1`, `--no-tts`, and no robot flags. Each process writes
under a unique batch/job subfolder of `--attempt-log-dir`; optional recordings
use the runner's existing session subdirectories. `runner_output.txt` preserves
stdout/stderr. A final table lists file, requested mode, decision and reason.
The default per-process safety deadline is 180 seconds, including model warm-up;
use `--timeout-s` if required. A missing/multiple session row, nonzero runner exit
or timeout makes the batch exit nonzero. INCOMPLETE is a logged outcome, not a
batch infrastructure failure. The batch helper does not enable file looping.

## Verification artifacts

`test_injection_source.py` covers pacing, frame ordering and timing, dropped
frames, EOF, looping, release/stop, decoder failure, both latest-frame readers,
CLI defaults/modes, camera routing, JSONL source, batch arguments and evaluator
separation/Wilson intervals. Real model startup and recording are exercised by
the smoke run, rather than mocked.

Full suite, from `liveness/`:

```powershell
.venv_auth/Scripts/python.exe -B -m unittest discover -p "test_*.py"
```

Final result: **747 tests in 112.553 seconds, OK (12 skipped)**, including
20 new injection tests. Full output is in `injection_full_tests_final.txt`. Earlier runs
exposed an edit-script Unicode encoding error and duplicate EOF logging; both
were corrected. The final run uses the exact command above without an encoding
override. `test_runner_eof_writes_exactly_one_incomplete_row` exercises the actual
runner and shutdown lifecycle with fake capture/models to prevent recurrence.

Six-second synthetic non-face video (90 frames at 15 FPS):

```powershell
.venv_auth/Scripts/python.exe -B inject_batch.py injection_smoke/synthetic.avi --mode passive --label SCREEN --attack-type inject_genuine_replay --attempt-log-dir injection_smoke/logs_final --record-dir injection_smoke/records_final
```

Output (absolute path shortened for readability):

```text
file | mode | decision | reason
...\injection_smoke\synthetic.avi | passive | DENY | no_face
```

Exit 0; exactly one session row; meta.json input_source matches the row;
recording complete=true. Artifacts: `injection_smoke/batch_output_final.txt`,
`injection_smoke/logs_final/`, `injection_smoke/records_final/`, and
`injection_smoke/eval_summary.csv`. Its injection acceptance is 0/1 with Wilson
95% CI [0, 0.7935]; APCER/ACER remain empty. This proves execution/logging with
non-face frames, not attack effectiveness or robot hardware behavior.

Additional EOF smoke: a one-second clip ends before the five-second PAD window.

```powershell
.venv_auth/Scripts/python.exe -B inject_batch.py injection_smoke/short.avi --mode passive --label SCREEN --attack-type inject_genuine_replay --attempt-log-dir injection_smoke/short_logs_final --record-dir injection_smoke/short_records_final
```

Verified final output: `short.avi | passive | INCOMPLETE | input_end_of_stream`.
See `injection_smoke/short_batch_output_final.txt`. This exercises the explicit
EOF branch and verifies a single incomplete row rather than duplicate shutdown
logging. Earlier `short_logs/` is retained as debugging evidence of the corrected
failure; use `short_logs_final/` for validation.
