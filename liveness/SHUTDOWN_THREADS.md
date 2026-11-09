# Research E2E shutdown / thread map (`--camera robot --robot-voice`)

Evidence from code **before** the cooperative-shutdown fix. Blocking sites are the
likely reason Ctrl+C and terminal close did not exit until Wi‑Fi dropped (MJPEG
TCP read blocked with **no read timeout**).

| Component | Thread name | `daemon` | Checks interrupt/stop? | Network timeouts |
| --- | --- | --- | --- | --- |
| **Main** | main | n/a | `while not interrupt.is_set()` in `run_session` | n/a |
| **LatestFrameReader** | `latest-frame-reader` | **yes** | own `_stop` only on `release()` | **none** — `cap.read()` |
| **ResearchDisplayLoop** | `research-e2e-display` | **yes** | `_stop` on `stop()` only | **none** — `cap.read()` |
| **YansheeRobotCapture** | none (sync `read`) | n/a | no | **none** — `cv2.VideoCapture(MJPEG URL)` |
| **RobotTtsWorker** | `robot-tts` | **yes** | `_stop` on `shutdown()` only | HTTP 8s default; **TTS idle wait up to 20s** without stop |
| **WebotsDecisionSender** | `webots-decision-sender` | **yes** | `_stop` on `close()` | socket connect/send 0.25s |
| **WebotsPreviewSender** | preview worker | **yes** | stop on `close()` | short TCP |
| **EnrollSpeechSequencer** | `enroll-tts` | **yes** | stops on `shutdown()` | via `speak_instruction` / robot worker |
| **Challenge 1** | main (interactive) | n/a | `interrupt_check` in loop | blocking **robot/laptop TTS** up to 20s+ |
| **Neck center** | main | n/a | no | HTTP 5–8s; `time.sleep` up to 0.5s |

## Exact blocking calls (pre-fix)

1. **`cv2.VideoCapture.read()`** on `http://<robot>:8000/stream.mjpg` inside:
   - `YansheeRobotCapture.read()` (`yanshee_robot_camera.py`)
   - `LatestFrameReader._loop` (`research_e2e_perf.py`)
   - `ResearchDisplayLoop._run` (`research_e2e_display.py`)
   FFmpeg backend can block until data or TCP close — matches “dies when Wi‑Fi disconnects”.

2. **`wait_tts_idle(..., timeout_s=20)`** in `RobotTtsWorker._run_one` — no session stop check.

3. **`job.done.wait(timeout=25)`** in `RobotTtsWorker.speak(..., blocking=True)` during Challenge 1.

4. **`LatestFrameReader.__init__`** — blocking `self._cap.read()` before the loop starts.

5. **Session `finally`**: `robot_voice.shutdown()` flush/join/delete and `display_loop.stop()` join can wait on (1) or slow robot HTTP.

## Diagnostics

On first Ctrl+C / Q / ESC, `session_shutdown.install_stack_diagnostics()` dumps all thread
stacks to `liveness/data/shutdown_stacks.txt` via `faulthandler`.

## Post-fix (current)

| Component | Change |
| --- | --- |
| **YansheeRobotCapture** | `_MjpegReader` thread (`requests` stream, 3s connect/read); `stop_event` on all reads |
| **LatestFrameReader / Display** | `daemon=True`; honor `stop_event`; no blocking OpenCV URL capture |
| **RobotTtsWorker** | `stop_event`; `wait_tts_idle(..., stop=)`; bounded `shutdown()` |
| **SessionShutdown** | Central `run_shutdown()` (≤1.5s robot steps); 3s watchdog `os._exit(130)`; second signal immediate exit; Windows `SetConsoleCtrlHandler` |
| **Challenge 1 / neck** | `interruptible_sleep` with shared stop |
