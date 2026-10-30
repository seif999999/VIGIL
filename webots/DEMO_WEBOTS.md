# VIGIL on the Webots robot - demo guide

Hybrid setup: your **real webcam** is the robot's eyes (the research runner
decides); **Webots** is the robot body and only *reacts* to the runner's decision
events. No video goes into Webots.

```
webcam -> live_research_e2e_auth.py (SCRFD -> FasNet -> FaceNet -> optional C1)
              |  JSON lines over TCP (runner = client)
              v
        127.0.0.1:5020  <-  Webots controller vigil_robot_listener (server)
                              -> body colour + Display text
```

Status honesty: the Webots side was verified with `fake_event_sender.py`
(scripted events, see "What was verified"). A full run with the live webcam and
the real runner has **not** been done yet - use the checklists below.

## 1. Launch order

**a) Webots first** (the controller must be listening before the runner connects)

```powershell
& "C:\Program Files\Webots\msys64\mingw64\bin\webots.exe" `
  "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\webots\worlds\vigil_indoor.wbt"
```

Press **Play** (real-time). The Display overlay (top-left of the 3D view) shows
`READY` and `listening :5020` on a blue-grey screen. If you cannot see the
overlay: menu **Overlays > VIGIL robot > display** (the saved layout already has
it on). The black camera overlay is expected - the camera is intentionally unused.

**b) Runner** (from the liveness folder, flags as in `RESEARCH_E2E.md`
plus the Webots/demo flags)

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\liveness"
.\.venv_auth\Scripts\python.exe live_research_e2e_auth.py --camera 0 `
  --facenet-preprocess scrfd_align `
  --enrollment-db data\identity_calibration\enrollments_proposed_scrfd_align.json `
  --facenet-window-agg median `
  --facenet-diag-capture-dir data\facenet_diag_captures `
  --webots-host 127.0.0.1 --webots-port 5020 --c1-steps 1 --label REAL
```

> **Check the base flags.** I could not find a record of the exact 28 Oct command
> in the repo; the base flags above are the latest research command in
> `liveness/RESEARCH_E2E.md`. Replace them with your 28 Oct flags if they differ -
> only `--webots-host/--webots-port/--c1-steps/--label` are needed for Webots.

- **Optional webcam preview on the robot display** (OFF by default): add
  `--webots-preview` (port `--webots-preview-port`, default 5021). A ~160x120
  JPEG at ~5 fps is shown above the status text; frames are dropped silently if
  Webots is not listening, and it never affects decisions or timing. Without it
  (or if the stream stops) the display looks as described below.
- Change `--label` per case: `REAL`, `UNENROLLED`, `PRINT`, `MOVING_PRINT`, `SCREEN`
  (ground truth written to every CSV row).
- `--c1-steps 1` = one head-turn prompt; `2` = ordered LEFT/RIGHT pair.
- Runner keys: **R** new attempt, **D** debug, **Q/Esc** quit.
- Per-attempt CSV: `liveness\attempt_logs\attempts_YYYYMMDD.csv` (git-ignored).

**c) No webcam? Test the robot alone**

```powershell
cd "C:\Users\smnam\OneDrive\Desktop\VIGIL IMPL\webots"
python fake_event_sender.py --list
python fake_event_sender.py --scenario all --delay 1.0
```

Scenarios: `genuine_accept`, `spoof_deny`, `uncertain_challenge_accept`, `retry_deny`.

Fake webcam preview (needs the same Webots world running; stop with Ctrl+C):

```powershell
python fake_preview_sender.py --seconds 30            # add --bad-every 9 to inject bad frames
```

## 2. What the robot shows

| Event from runner | Body colour | Display text |
|---|---|---|
| (idle / abandoned attempt) | blue-grey | `READY` + `listening :5020` |
| `attempt_start` | blue | `Checking...` |
| `decision CHALLENGE1_REQUIRED` | orange | `Checking...` (until the prompt) |
| `challenge_prompt` | orange | `Look LEFT, / then RIGHT` (1 step: `Look LEFT`); current step bright, others dim |
| `challenge_result` passed | blue | `Checking...` (fresh 5 s check follows) |
| `decision RETRY` | yellow | `TRY AGAIN` (2.5 s, then back to `Checking...`) |
| `decision ACCEPT` (final) | green | `ACCESS GRANTED` |
| `decision DENY` / `CHALLENGE2_UNAVAILABLE` (final) | red | `DENIED` |

ACCEPT/DENY **stay on screen until the next `attempt_start`** (press **R** in the
runner). The robot does not distinguish spoof / no-face / unknown - that detail
is in the CSV (`deny_kind`).

## 3. Demo checklists

Reset between cases with **R**; change `--label` by restarting the runner.

**Case 1 - genuine enrolled person accepted** (`--label REAL`)
- [ ] Webots Playing, robot shows `READY`; runner started, console shows the Webots sender line.
- [ ] Enrolled user faces the webcam, frontal, good light.
- [ ] Robot: blue `Checking...` for about 5 s, then green `ACCESS GRANTED`.
- [ ] CSV row: `final_decision=ACCEPT`, `scenario_label=REAL`, `webots_connected=True`.

**Case 2 - photo / replay blocked** (`--label PRINT`, `MOVING_PRINT` or `SCREEN`)
- [ ] Show a printed photo (or a screen replay) of the enrolled user.
- [ ] Robot: blue, then red `DENIED` (or yellow `TRY AGAIN` first if frames were invalid).
- [ ] CSV: `final_decision=DENY`; `deny_kind=spoof` when PAD says SPOOF.
      `no_face` / `unknown_identity` / `other` mean it was denied for a different reason - note that for the thesis.
- [ ] Known limitation (from `KNOWN_LIMITATION` in the runner): a *moving* print can fool FasNet; record it honestly.

**Case 3 - uncertain genuine triggers the challenge** (`--label REAL`, enrolled user)
- [ ] The challenge only starts when PAD is UNCERTAIN (median real score between 0.85 and 0.95) **and** identity matches. You cannot force it; vary light/distance/angle until the PAD result is UNCERTAIN. Rehearse the visuals first with `fake_event_sender.py --scenario uncertain_challenge_accept`.
- [ ] Robot turns orange and shows `Look LEFT` (or RIGHT; two lines with `--c1-steps 2`); the runner speaks the same instruction.
- [ ] Turn the head as instructed. Robot returns to blue `Checking...`, then green `ACCESS GRANTED` if the same person passes the fresh check (otherwise red `DENIED`).
- [ ] CSV: `c1_sequence`, `c1_result=PASS`, `final_decision=ACCEPT`.

## 4. Troubleshooting

| Symptom | Check / fix |
|---|---|
| Display footer says `PORT 5020 BUSY` | Another process holds 5020. `netstat -ano \| findstr :5020`, then `taskkill /PID <pid> /F` (often an old Webots controller: close Webots fully). The controller retries every 2 s. Or use another port: set `VIGIL_WEBOTS_LISTEN_PORT` before starting Webots and pass the same `--webots-port`. |
| Robot stays `READY` while the runner works | Start order: Webots **Playing** first. The sender is fire-and-forget: events sent while Webots was not listening are dropped (reconnects every 2 s). Press **R** in the runner to send a fresh `attempt_start`. Confirm the link with `fake_event_sender.py`. |
| `fake_event_sender.py` says "cannot connect" | Webots not Playing, world not loaded, or controller crashed (open the Webots console, bottom panel). |
| Windows Firewall prompt | The controller listens on `127.0.0.1` only, so normally none. If asked, allow on **Private** networks only; never "Public". |
| Controller does not start / `python` not found | Webots uses **Tools > Preferences > Python command** (currently `python`, which resolves to `C:\Program Files\Python313\python.exe`). If it resolves to the Microsoft Store stub, set the full path there. The controller needs only the standard library plus Webots' own `controller` module. |
| Display overlay not visible | Menu **Overlays > VIGIL robot > display**. |
| Old behaviour (camera streaming to :5010) | The world now uses `vigil_robot_listener`. The old `vigil_camera` controller still exists, but the world no longer fits it as-is: the robot camera is now 64x48 (was 640x480) and `supervisor` is TRUE. To use the HMAC path again, set `controller "vigil_camera"`, `supervisor FALSE` and the camera back to `width 640` / `height 480`. |
| Robot not visible / view looks sideways | The world must declare `coordinateSystem "NUE"` (Y-up). Without it Webots R2025a loads this file as ENU (Z-up) and the robot falls out of the scene. The single Viewpoint `robot_and_display` uses the rotation `-0.5774 0.5774 0.5774 2.0944` to look along -Z with +Y up. |
| Robot shows a final state from a previous attempt | By design; it clears on the next `attempt_start` (press **R**). |

Optional env vars (set before launching Webots): `VIGIL_WEBOTS_LISTEN_HOST`,
`VIGIL_WEBOTS_LISTEN_PORT`, `VIGIL_WEBOTS_PREVIEW_PORT`, `VIGIL_WEBOTS_SNAPSHOT_DIR` (debug: saves a PNG of
the 3D view after each state change plus `body_color.log`).

## 5. What was verified (and what was not)

Seen in Webots R2025a on this machine with the real `vigil_indoor.wbt` and
`fake_event_sender.py`:
- the world loads, the new controller starts, listens on :5020 and accepts the sender;
- Display overlay screenshots for `READY`, `Checking...`, `ACCESS GRANTED`,
  `DENIED`, `TRY AGAIN`, and the orange `Look LEFT, / then RIGHT` with the current step highlighted;
- body `baseColor` values read back from the scene for idle/checking/challenge/retry/accept/deny.

Also seen (screenshots of the real Webots window in `webots/screenshots/`):
the robot body and the on-robot screen both visible in the 3D view and changing
colour for checking (blue), ACCEPT (green), DENY (red) and CHALLENGE (orange).
Rendered tones are lighter than the pure RGB values (lighting), red reads
salmon-pink, and the on-robot screen texture is washed out compared with the
Display overlay (top-left), which shows the exact colours.

The `PORT 5020 BUSY` footer was seen once by accident (a second Webots instance
held the port).

Preview (seen in Webots with `fake_preview_sender.py`, see
`screenshots/webots_preview.png`): a moving image with an advancing frame
counter above the status text on both the Display overlay and the on-robot
screen; injected bad/truncated JPEGs were ignored; when the stream ended the
display returned to the normal centred text.

**Not** verified: a live webcam run with the real runner (including
`--webots-preview` with the real camera), and client reconnect in the running
simulation (covered only by unit tests).

## 6. World fixes (found while verifying)

- `WorldInfo coordinateSystem "NUE"` added: Webots R2025a otherwise loads this
  Y-up scene as ENU, with gravity along -Z.
- The robot had `physics` but the floor has no collision shape, so it fell
  through the floor (y = -453 m after 300 steps). `physics` removed: the robot
  stays put.
- Two `Viewpoint` nodes (Webots warns) replaced by one framing robot + screen.
  The old `poster_alignment_check` viewpoint (see `SCENE_GEOMETRY.md`) is gone.
- Unused robot camera shrunk to 64x48 so its (always shown) overlay no longer
  covers the 3D view.
- A screen quad was added as child of the `Display` node so the robot's display
  is visible on the robot itself.
- Harmless console warning: poster texture is not a power of two (rescaled).
