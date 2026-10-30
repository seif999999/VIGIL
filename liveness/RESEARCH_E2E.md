# LOCAL RESEARCH end-to-end authentication test

Integrated physical test for SCRFD + **frozen FasNet temporal PAD** + FaceNet + Challenge 1.

**Not production.** Default `live_friend_auth.py` is unchanged.

## Thesis rule (Challenge 1)

Challenge 1 triggers **only** when the joint assessment is UNCERTAIN — never when FasNet is confidently REAL and FaceNet is a confident MATCH.

## Stage readiness

| Stage | Status |
|-------|--------|
| SCRFD | Implemented |
| FasNet frozen PAD (5s median REAL@0.95 / SPOOF@0.85 / min_valid=5) | Implemented |
| FaceNet binary MATCH (L2 &lt; 9.0) / UNKNOWN (≥ 9.0) | Implemented (thr UNVALIDATED) |
| FaceNet PAD-window agg `min` (default) / `median` (opt-in) | Implemented (research) |
| FaceNet identity UNCERTAIN zone | **NOT AVAILABLE** — no GENUINE/IMPOSTOR calibration evidence yet |
| Challenge 1 on PAD UNCERTAIN + MATCH | Implemented |
| Challenge 1 on REAL + MATCH | **Disabled** (thesis) |
| Challenge 2 voice | **NOT_IMPLEMENTED** |
| Default live auth | Unchanged |

## Supported joint policy

| PAD | Identity | Outcome |
|-----|----------|---------|
| REAL | MATCH | **ACCEPT** (direct) |
| UNCERTAIN | MATCH | **Challenge 1** |
| SPOOF | * | **DENY** |
| * | UNKNOWN (L2 ≥ 9.0) | **DENY** (binary rejection — not “UNCERTAIN”) |
| * | UNAVAILABLE | **DENY** |
| INVALID/ERROR | * | **RETRY** then fail closed |

After Challenge 1 gesture OK → **return-to-center** (SCRFD |yaw| band + short hold, timeout fail-closed) → fresh 5s PAD. Immediate post-C1 collection while still LOOK_LEFT/RIGHT leaves SCRFD profile crops that DeepFace OpenCV rejects (`opencv_confidence_le_0_fallback` → FaceNet UNAVAILABLE). Post-C1 REAL+MATCH → face-stage ACCEPT (research). Post-C1 still UNCERTAIN → Challenge 2 unavailable (fail closed). Gesture alone never ACCEPT. Flags: `--post-c1-recenter-*` / `--no-post-c1-recenter` (A/B only).

## Challenge 1 (research E2E only)

- Exactly **one** randomized instruction from **`LOOK_LEFT` / `LOOK_RIGHT` only**.
- `LOOK_UP` / `LOOK_DOWN` remain implemented in pose/session code but are **not** selected in research E2E.
- Multi-step sequences disabled in this tool (production `live_friend_auth` unchanged; production may still sample all four).
- **Blocking TTS**: spoken line finishes, brief pause, then the move window opens.
- Default move window **18s** (`--c1-timeout-ms`); HUD shows LISTEN vs MOVE + countdown.

## Not yet implementable

Without a calibrated FaceNet gray zone:

- Confident REAL + identity UNCERTAIN → Challenge 1
- Both UNCERTAIN → Challenge 1

Collect distances first with `live_identity_calibration.py` (GENUINE / IMPOSTOR). Do not invent identity uncertainty thresholds.

## Known limitation

Moving printed photographs can sometimes fool FasNet and landmark head-motion checks. Integration does not eliminate this.

## FaceNet window aggregation (research)

Per-frame score is still **min L2 to the enrollment gallery**. Only the **5s window reduce** can change:

| Flag | Window MATCH rule |
|------|-------------------|
| `--facenet-window-agg min` (default) | `min(L2) < 9.0` |
| `--facenet-window-agg median` (experimental) | `median(L2) < 9.0` |

Threshold **9.0** stays `UNVALIDATED_FRIEND_THRESHOLD`. No identity UNCERTAIN zone. Logs include `AGG_COMPARE` (min vs median) every window.

Evidence motivating median (exclude impostor window #1 as invalid):

- Genuine JSONL: 964/972 valid frames &lt; 9.0; 5s window medians ≈ 1.87–7.29
- Impostor windows #2–#10 medians ≈ 11.3–11.9; window #2 falsely ACCEPTed under **min** (min=8.02, med=11.93, 8/34 below thr)

## Launch

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"; python live_research_e2e_auth.py --camera 0
```

Experimental median retest (impostor / next physical run):

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"; python live_research_e2e_auth.py --camera 0 --facenet-window-agg median
```

HUD: left panel with live FasNet/FaceNet, joint decision, 5s PAD countdown + progress bar, window #, valid counts, C1/C2 status. **R**=reset, **Q**=quit, **D**=debug, **C**=arm one FaceNet diag capture (if capture dir set).

## Research fail-closed FaceNet evidence (local E2E only)

Research E2E **omits** FaceNet distances unless:

1. SCRFD crop is non-empty / non-uniform  
2. DeepFace opencv extract reports **`confidence > 0`** (rejects whole-crop fallback)  
3. Nearest gallery hit is **not** a low-norm enrolled vector (`gallery_norm < 6` **and** L2 `< 9`) — dirty attractors such as gallery[22]

OpenCV conf&gt;0 can still fire on blurry / extreme-expression crops that collide with unclean gallery rows (2026-10-27 frames #5/#27). Invalid samples never enter the median/min window list → all-invalid windows → `identity_unavailable` → **DENY**.

This is **not** a query-norm MATCH threshold and does **not** change production `live_friend_auth` or `enrollments.json`. Console logs are ASCII-safe for Windows cp1252 / Tee-Object.

Gallery audit / proposed clean set (does not overwrite live enrollments):

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"
.\.venv_auth\Scripts\python.exe audit_enrollment_gallery.py
```

Outputs: `data/identity_calibration/enrollment_gallery_audit.json`, `enrollments_proposed_clean.json`.

**Preprocessing (research prototype):** `--facenet-preprocess scrfd_align` warps the full frame with SCRFD 5-point landmarks into FaceNet 160×160 (no DeepFace OpenCV redetect). Requires a matching proposed gallery (do **not** pair with legacy `enrollments.json`):

```powershell
.\.venv_auth\Scripts\python.exe build_proposed_scrfd_gallery.py
.\.venv_auth\Scripts\python.exe bench_facenet_preprocess_scrfd.py
.\.venv_auth\Scripts\python.exe live_research_e2e_auth.py --camera 0 --facenet-preprocess scrfd_align --enrollment-db data\identity_calibration\enrollments_proposed_scrfd_align.json --facenet-window-agg median --facenet-diag-capture-dir data\facenet_diag_captures
```

**Continuity before ACCEPT (research):** require ≥5 valid FaceNet evals, trailing 3 MATCH same identity, and last valid eval within 8 frames of window end. Blocks windows #5/#6-style ACCEPT from one early MATCH then a streak of invalids. PAD/FaceNet thresholds unchanged; production `live_friend_auth` unchanged.

**Unsupported pose (research):** SCRFD-align still gates embed at `|yaw|≤0.55` and `iod≥12px` (do not raise/lower from genuine-only pressure — extreme profile collapses SCRFD eyes to iod≈1–4px and open embeds can hit L2≈2.7–4.3). When a PAD window is REAL/UNCERTAIN but identity is UNAVAILABLE because almost all invalids are `extreme_yaw_for_embed` **or** `interocular_too_small` (same profile family), research E2E enters **FACE CAMERA** recenter (≤2×/attempt), clears all prior identity evidence, then collects a **fresh** 5s PAD/FaceNet window (continuity still required; never auto-ACCEPT). Duplicate camera/buffer frames (same crop hash or identical L2+norm) do not count as independent FaceNet evidence. Timeout or exhausted recenters → DENY.

## Collapsed-embed false ACCEPT (head turn) — research findings

**CONFIRMED mechanism (not a true impostor≈enrollee match):**

1. Research E2E crops via SCRFD, then FaceNet preprocess runs DeepFace `opencv` `extract_faces(..., enforce_detection=False)`.
2. When opencv finds no face, it returns the **whole crop** with `confidence=0` and **no eyes**.
3. That input yields a **collapsed** embedding (norm ≈ 3.7–4.5).
4. Gallery contains low-norm enrolled rows (e.g. indices 8/10/11/22, norms ≈ 4.13–5.54). Blank probes MATCH **gallery[22]** at L2 ≈ **1.96**.
5. `VIGIL_IMPOSTOR_MEDIAN.log` window **#4**: all 21 evals MATCH, median L2≈**1.91**, emb_norm≈**4.1–4.5** (vs DENY windows emb_norm≈**13**). Median aggregation cannot help when every frame is collapsed.
6. Research floor `RESEARCH_MIN_QUERY_EMBED_NORM=2.0` does **not** block norms 3.7–4.5. Threshold 9.0 unchanged (still UNVALIDATED).

**Not proven without capture:** that every head-turn ACCEPT is only opencv-fallback (vs profile of enrollee on Camo, face switch, etc.). Use diagnostics below.

### Diagnostic retest (forward / left / right)

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"
.\.venv_auth\Scripts\python.exe live_research_e2e_auth.py --camera 0 --facenet-window-agg median --facenet-diag-opencv --facenet-diag-capture-dir ".\data\facenet_diag_captures" --facenet-diag-capture-mode suspect
```

Protocol (unenrolled person; enrollee not in view; exclude first window if subject unconfirmed):

1. **Forward face** — expect DENY, `emb_norm≈13`, `gal_idx` high-norm, `ocv_conf>0`, `ocv_eyes=True`.
2. **Sustained look LEFT** (~5s window) — watch for `suspect_collapsed_embed`, `emb_norm≈4`, `gal_idx=22` (or other low-norm), `ocv_conf=0`.
3. **Sustained look RIGHT** — same checks.
4. Optional: press **C** once to force-save frame+crop for visual review (local only).
5. Repeat with **genuine enrollee** forward/left/right; compare `gal_idx` / norms / yaw.

Do not treat unit tests as a security fix. Do not invent pose/norm gates without further evidence.

## False-ACCEPT investigation (research diagnostics)

Stdout now logs (no images/embeddings persisted):

- `FACENET_EVAL frame=#N … L2=… emb_norm=… fresh=fresh`
- `FACENET_REJECT … low_embed_norm=…` (research-only query-norm floor 2.0)
- window summary: `min_L2` / `med_L2` / `max_L2` / `below_thr=k/n` / `disagree=…`
- `WARN identity_min_median_disagreement` when min MATCH but median ≥ 9.0
- `ACCEPT_DIAG … evidence=… facenet_frame_age=… per_eval_L2=[…]`

**Physical retest (unenrolled person, enrollee not in view):**

1. Prefer a non-Camo / physical webcam index if available (`--camera N`).
2. Run E2E; complete ≥7 consecutive 5s windows without pressing R mid-window.
3. Save the full console transcript.
4. For each ACCEPT, check `ACCEPT_DIAG`: `n_below`, `disagree`, `per_eval_L2`, `emb_norm` on prior `FACENET_EVAL` lines, `evidence=fresh`.
5. Optionally run standalone identity calibration on the same camera / same impostor:

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"; python live_identity_calibration.py --camera 0 --label IMPOSTOR
```

Compare per-frame L2 distributions to E2E `FACENET_EVAL` lines. Do not treat unit tests as a security fix.
