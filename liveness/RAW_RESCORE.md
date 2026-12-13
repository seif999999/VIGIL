# Offline raw model rescore

Run from `liveness/`:

```powershell
.venv_auth/Scripts/python.exe -B raw_rescore.py --audit-only
.venv_auth/Scripts/python.exe -B -m unittest test_raw_rescore
.venv_auth/Scripts/python.exe -B raw_rescore.py
```

The default dataset is `../robot_eval_20261207`, output `raw_rescore/` below that
dataset. Explicit `--sessions`, `--records`, `--gallery`, `--out`, and
`--reenroll-utc` support other datasets. Injection session logs are discovered
recursively; without their own record metadata/timestamps and frames they are
coverage-only, never reconstructed from source AVIs or another live attempt.

## Predeclared protocol (before inference)

* Detector: existing SCRFD-2.5G_KPS weights, 640x640, confidence .5. Choose the
  largest bounding-box area and record all face counts. No multiple-face veto.
* PAD: checkpoint-native BGR expanded crop, 2.7x V2 and 4x V1SE, 80x80 float32
  NHWC. Local ONNX graphs already output softmax; class 1 is REAL. Raw decisions
  use V2 only. V1SE and their arithmetic mean are separate diagnostics.
* FaceNet: existing SCRFD five-point template, LMEDS partial affine, 160x160 BGR,
  NHWC float32 /255 (same live aligned contract). No pose/eye-distance checks,
  face-size, blank-image variance, norm floors, gallery norm veto, normalization,
  continuity, deduplication, tail, gray-zone or recenter gates. Invalid JPEGs,
  absent detections, invalid/nonfinite landmarks/affines/embeddings remain explicit
  failures. Frontal `embeddings` only; `turned_embeddings` are unused.
* Claim: for participant `seif` at/after the first corrected session using Seif6
  (`2026-12-07T11:20:05.849410+00:00`), use `seif6`, including Seif attack trials.
  This timestamp is an observed session boundary, not an exact enrollment event.
  Before that or for other participants, first nonempty events
  `c1_result/window_close/c2_sentence_issued.expected_identity`, then sessions
  `matched_id`. The latter is an inferred expected identity, not a verified
  externally supplied claim. Each rule is recorded in coverage.csv. Distances
  are minimum raw L2 to that identity's frontal templates; independent best
  identity and distance over the complete gallery are saved.
* Window membership: saved frame capture `frames.csv.perf_t`, half-open
  `[window_open, window_open+W)`, W = 1,2,3,5 seconds. The window must have a
  recorded passive closing timestamp at least W seconds later. Never include
  challenge frames or carry live continuity/identity prefixes into a window.
  Use the **first** pre-challenge opening and first pre-challenge close, and
  similarly first post-C1 opening/close. This intentionally ignores small-face
  reset openings within that interval: no retries/restart rescue. Other later
  retry windows do not rescue a failed first interval. `windows_raw.csv` makes
  both chosen intervals, modality sample counts and coverage failures explicit.
* PAD = mean of available V2 REAL probabilities; identity = median of available
  claimed L2 distances. Reduce modalities independently; no minimum count gate.
  No valid PAD or identity score is a rejection. Missing JPEG/timeline evidence,
  incomplete metadata, or a short/unclosed interval is `not_evaluable`.
* S1 = raw window. S2 = pre and (when observed after successful steps) post window
  AND all recorded C1 **step** outcomes pass. Live `c1_result.passed` may include
  diagnostic face vetoes and is deliberately not substituted for step success.
  Failed steps determine DENY even without a post window; passed steps without
  a saved post window are not evaluable. S3 = pre-C2 window AND recorded C2
  result; absent C2 is always `not_evaluable`, even if raw PAD/L2 would reject.
  Recorded C2 retains its live ASR/speaker/lipsync/face gates; no audio models are
  rerun, so this is not a raw ablation of the internal C2 system.
* Sweep: PAD .500 through .999 inclusive in .001 steps; L2 6 through 12 inclusive
  in .25 steps. Accept iff every required window PAD >= threshold and L2 <
  threshold. Decisions are streamed into gzip CSV to limit RAM/disk use.
* Primary comparison W = **5 seconds**, fixed before scoring. Report all four W
  separately, never select W using attack outcomes. For each mode and W, select
  highest empirical Seif baseline FRR **not above** .10 and independently .20;
  ties: higher PAD, then lower L2. Attack performance never breaks ties. A mode
  with missing baseline evidence or no feasible pair is explicitly **infeasible**;
  do not silently choose a point above target or drop unevaluable genuine trials.
* Deduplicate session IDs, preferring completed lifecycle rows over INCOMPLETE.
  The supplied corrected sessions are authoritative; apply the existing
  `label_corrections.txt` d91db2a1 PRINT correction idempotently. Dryrun is a
  separate cohort in every aggregate. Injection is a separate source, never
  pooled into physical APCER. Unenrolled trials, if supplied, are impostor FAR,
  not presentation APCER. INCOMPLETE/not_evaluable never count as accept/reject.
* Wilson 95% binomial CIs use evaluable denominators; report missing counts.
  Single-person repeated trials are correlated, so nominal CIs do not establish
  population performance. Operating-point results reuse tuning data, not holdout.

## Outputs

`coverage.csv`, `frames_raw.csv`, `cache/<sid>.csv` and fingerprint sidecars,
`windows_raw.csv` (fixed first intervals), `live_windows_raw.csv` (diagnostic scores
for every completed live window, including later resets/retries),
`decisions.csv.gz` (attempt x W x threshold pair),
`summary.csv.gz` (mode x attack x condition x source x cohort x setting),
`operating_points.csv`, `operating_point_metrics.csv`, `live_summary.csv`,
`det.csv`, `det_<mode>.png`, `manifest.json` with input/model/gallery hashes and
runtime. PNGs use OpenCV already installed here; they show linear-axis empirical
DET-style curves at fixed L2=9, with one line per W; physical attacks are pooled
only for that diagnostic plot. Empty attack denominators are labeled, not zero.
Operating-point metrics include live-all and live-on-raw-evaluable cohorts.

Cache commits atomically per record. Changing the scorer, model, gallery, claim,
timeline or image size/mtime invalidates it. Interrupted records rerun; complete
records skip inference. One frame is decoded at a time; no image arrays retained.
All four ONNX sessions use one CPU thread. No weights are downloaded.

The CLI executes tasklist before models are loaded. With Python present it
checks command lines and waits 60 seconds between polls while another live,
injection, rescore, or discovery-test job is running. Inspection failure aborts
without inference. The full test suite must be guarded separately the same way:

```powershell
.venv_auth/Scripts/python.exe -B -c "from raw_rescore import wait_for_idle; wait_for_idle()"
# Only after a successful check:
.venv_auth/Scripts/python.exe -B -m unittest discover -p "test_*.py"
```

The scorer's lock prevents concurrent invocations into the same output directory;
it cannot prevent a separate uncoordinated live job from starting later. A stale
lock after a killed process requires verifying its PID is gone before removal.

## Interpretation limits

Saved JPEGs are compressed, captured at the recorder cadence and may omit live
evaluations. Capture time differs from model evaluation time. These reruns measure
this saved evidence, not an identical replay of model inputs. The current gallery
is frozen by hash for this run; session metadata does not snapshot historical
gallery contents. Enrollment quality filters remain embodied in those templates.
Acquisition, robot pose, challenge choice and challenge admission were determined
by the enhanced live system. Missing counterfactual challenges cannot be recovered
offline. Raw vs live therefore compares recorded attempts under these constraints,
not independent systems deployed under matched acquisition. No live files/defaults
or files under `data/identity_calibration/` are written.
