# Record once, evaluate variants

Run commands from `liveness/`. Recording is off unless `--record-dir DIR` is
specified. `--condition TEXT` is a logging-only label, alongside lighting.
Existing decision thresholds, challenge prompts, HUD, TTS and configured timing
are unchanged. The recorder observes attempts even without `--live-enroll`.

Replace the example robot IP below with your robot's IP. Keep the same existing
gallery, model and camera options used for your normal session.

```powershell
# Passive (S1)
.venv_auth/Scripts/python.exe live_research_e2e_auth.py --mode passive --camera robot --robot-ip 192.168.1.100 --record-dir research_records --condition baseline --attack-type none --participant P01

# Random head challenge (S2)
.venv_auth/Scripts/python.exe live_research_e2e_auth.py --mode random --camera robot --robot-ip 192.168.1.100 --record-dir research_records --condition dim --attack-type head_turn_replay --participant P01

# Voice-only challenge
.venv_auth/Scripts/python.exe live_research_e2e_auth.py --mode voice_only --camera robot --robot-ip 192.168.1.100 --c2-mic robot --record-dir research_records --condition noise --attack-type control_wrong_sentence --participant P01

# Existing S3 mode is supported too
.venv_auth/Scripts/python.exe live_research_e2e_auth.py --mode random_voice --camera robot --robot-ip 192.168.1.100 --c2-mic robot --record-dir research_records --condition baseline
```

Each `research_records/<session_id>/` contains:

- `frames/000000.jpg`, etc.: raw frames received by the runner, JPEG quality 95,
  before HUD drawing. This observes the existing latest-frame reader's reads;
  it does not change the acquisition/drop/freshness policy. Repeated reads of a
  camera sequence can therefore appear as separate received frames.
- `frames.csv`: index, receipt perf time/UTC, exact runner phase name, active
  C1 instruction/step and C2 sentence ID. Index gaps in JPEGs indicate dropped
  images; their timeline rows remain when metadata capacity permits.
- `per_frame.jsonl`: evaluated-frame association, original PAD observation
  fields, bbox `[x,y,w,h]`, face width, grayscale means, per-identity L2s when
  available, matched candidate, yaw/pitch when computed, identity usability,
  continuity diagnostics and exact PAD window ID. `in_pad_window` is finalized
  true only for windows that actually closed; abandoned/reset windows are false.
  C1/C2 evaluations are logged too; unavailable model outputs are null.
- `events.jsonl`: issued prompts/steps, C1 results, C2 issue/response/result,
  PAD open/close including live route/identity/continuity inputs, and final result.
- `audio.wav`: the C2 runtime's full capture, through the existing 16 kHz mono
  PCM16 WAV writer. Aborted captures can contain no speech. No audio is invented
  if the microphone never starts.
- `meta.json`: labels, thresholds/continuity configuration, source, received-read
  FPS, image/metadata drop counts, completeness/failure status, git HEAD and source
  SHA256s (the checkout may contain uncommitted code).

The session JSONL retains its existing fields and gains `record_path` (empty
when disabled); `condition` is inside `labels`, like `lighting`. Added attack
types: `head_turn_replay`, `deepfake_screen`, `control_wrong_direction`,
`control_wrong_sentence`, `control_other_reader`,
`control_replay_voice_live_face`.

Encoding, brightness calculations and disk IO run in one daemon worker. The
image queue holds 32 raw snapshots; the separate metadata queue holds 256
items. Both are bounded and nonblocking for producers. Overload drops/counts
items; metadata loss makes replay unavailable. Codec/filesystem errors disable
the observer with a warning. Recording rejects paths under `liveness/data` and
never overwrites an existing attempt directory. Files/markers are finalized
when the runner shuts down normally; allow it to exit before replay. A forced
process termination or a disk write stuck beyond the two-second shutdown drain
can leave an incomplete recording. Received-read FPS is not sensor FPS.

## Replay

Supply attempt directories or their parent directory, plus the existing session
JSONL file(s). Output directory must be new. Existing recordings/logs are read-only.

```powershell
.venv_auth/Scripts/python.exe replay_variants.py research_records --sessions logs/sessions_20261128.jsonl --output-dir replay_results
```

Use the actual session log path from your existing `--attempt-log-dir` setting.
The default threshold/window grid has 350 variants, including baseline:
windows 1/2/3/4/5 seconds, PAD REAL .80/.85/.90/.95/.98/.99/.995, and
L2 match 6.5/7/7.5/8/9, each with continuity on/off. Other dimensions stay at baseline to keep the run small. A small
JSON grid can select dimensions; unspecified dimensions use baseline values.
Baseline is always included. For example, save this as `variant_grid.json`:

```json
{
  "window_s": [5.0, 3.0, 2.0],
  "pad_real_min": [0.99, 0.95],
  "aggregation": ["median", "mean", "p25"],
  "l2_match": [7.0, 7.5, 8.0],
  "l2_unknown": [9.0],
  "motion_gate": [false, true],
  "min_face_gate": [false, true]
}
```

```powershell
.venv_auth/Scripts/python.exe replay_variants.py research_records --sessions logs/sessions_20261128.jsonl --grid variant_grid.json --motion-max-pct 8 --min-face-px 80 --output-dir replay_small

# Simple binary policy: 175 threshold/window combinations + original baseline = 176
.venv_auth/Scripts/python.exe replay_variants.py research_records --sessions logs/sessions_20261128.jsonl --preset simple_baseline --output-dir replay_simple
```

`attempts.csv` has labels, condition, live outcome/reason, first-window motion,
baseline comparison and one `DECISION|reason` column per variant. `summary.csv`
and the printed table group by variant/mode/attack_type/condition and report N,
accepted/rejected, not_evaluable (including a separate not_evaluable_challenge_not_run count), genuine rejection rate for `none`, attack
acceptance rate otherwise, and Wilson 95% bounds. Rates use `evaluable_N`, never
silently count missing evidence as rejection. Baseline checks compare both
decision and reason; nonmatches/unreproducible cases print details and return
exit code 1. CLI/input errors return 2.

Window selection starts at the live PAD start time and includes the first
evaluation at or beyond the duration boundary, exactly as the buffer does.
PAD minimum valid count uses the existing `min_valid_for_window` policy. PAD
median/mean reuse existing aggregation functions; p25 uses the lower REAL
quartile and upper SPOOF quartile (NumPy linear interpolation), the same validity
filter and state classifier. Additional JSON grid dimensions:

- `identity_reducer`: `recorded` (default, meta.json min/median), `median`, `min`.
- `continuity`: `on` (default, exact recorded ContinuityConfig), `off` (no
  five-evaluation floor, deduplication, identity-switch veto, last-three check,
  or tail-age check). Off reduces only usable per-frame L2s in the selected
  window and omits window-opening history; no usable L2s means UNAVAILABLE.
- `identity_mode`: `ternary` (default, MATCH <7 / UNCERTAIN <9 / UNKNOWN;
  S1 denies UNCERTAIN), `binary` (MATCH strictly below `l2_match`, otherwise
  UNKNOWN; `l2_unknown` is ignored).
- `pad_mode`: `ternary` (default), `binary` (median REAL mass >= `pad_real_min`
  accepts; otherwise rejects using the routing token SPOOF, ignoring the
  SPOOF band and `aggregation`). PAD validity/minimum-evidence rules remain.

`simple_baseline` fixes continuity off, binary identity/PAD, median identity.
With `--grid`, unspecified dimensions use baseline values before preset values
are applied; conflicting preset dimensions are errors. Baseline is always
included separately and its decision/reason mismatch check is unchanged.
Continuity on retains its recorded match threshold even when `l2_match` varies.

Motion is `100 * sqrt(var(center_x) + var(center_y)) / median(face_width)` over
evaluated faces in the selected window. Motion > threshold denies; equality
passes. The face-size gate denies if any detected face width in that window is
below the limit. Missing evidence is unavailable, never an assumed gate pass.

Every pre-challenge and post-C1 PAD/identity window is varied. C1/C2
results stay as recorded and are combined using the real routing functions,
including same-person checks, random hard-deny retention and unavailable C2's
logged `DENY`. Recorded retry/recenter paths are reused only when that route is
unchanged. Newly required challenges that never ran are marked
`not_evaluable_challenge_not_run`; they are excluded from rate denominators.
Challenges issued without a result, changed identity bindings,
changed retry/recenter sequencing, incomplete windows, missing metadata, and
recenter timeout/interruption outcomes that lack a replayable decision window
are explicitly `UNREPRODUCIBLE`. This is a conditional offline sensitivity
study; it cannot predict how someone would respond to a different challenge.
Window-open events preserve any continuity/identity history already present
when the live buffer starts, including history retained across an abandoned
window. Continuity-on replay includes that history to reproduce its policy.

`--rerun-models` is a reserved TODO and exits with an explicit error. Reusing the
live model code safely also needs the precise gallery/preprocessing provenance;
this implementation deliberately uses logged scores. No new camera source was
added. Norm-floor, pose-gate and low-norm gallery-veto frames whose embeddings
or usable L2s were never recorded stay unusable, even with continuity off.
Removing those gates requires `--rerun-models`, which is still TODO. No embeddings
or distances are fabricated. Timestamped synthetic fixtures and the existing fake-camera runner
harness provide the robot-free self-test.

```powershell
.venv_auth/Scripts/python.exe -m unittest test_research_recording
.venv_auth/Scripts/python.exe -m unittest discover -p "test_*.py"
```

Hardware camera/microphone throughput and physical robot behavior still require
an actual robot run; fake-camera tests do not validate those properties.
