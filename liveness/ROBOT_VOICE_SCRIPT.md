# Yanshee robot voice script

Generated from `robot_voice_catalog.py` (constants in `robot_voice.py`,
`live_enrollment.py`, `challenge1_pose.py`). Laptop TTS is muted when
`--robot-voice` is on.

## Phrase table

| Order | Phrase | Trigger | Minimal | Full | Mode |
| --- | --- | --- | --- | --- | --- |
| 1 | Please look at the camera. | AttemptTelemetry.start (new attempt_id, once per attempt) | yes | yes | challenge, passive |
| — | Please look at the camera. | PAD route decision=RETRY | yes | yes | challenge, passive |
| — | I cannot see you clearly. Please look straight at the camera. | speak_instruction('Face the camera') during post-C1 or unsupported-pose recenter | yes | yes | challenge |
| last | Access granted. Welcome, <name>. | Final ACCEPT (matched identity spoken via speech_display_name) | yes | yes | challenge, passive |
| last | Access denied. | Final DENY minimal (spoof, unknown, challenge fail, uncertain, generic) | yes | no | challenge, passive |
| last | I cannot see you clearly. Please look straight at the camera. | Final DENY minimal (no_face or pad_n_valid==0) | yes | no | challenge, passive |
| last | No one is registered yet. Please press E to register. | Final DENY minimal (empty gallery + identity_unavailable) | yes | no | challenge, passive |
| last | Access denied. I do not recognise you. | Final DENY (deny_kind=unknown_identity) | no | yes | challenge, passive |
| last | Access denied. This does not look like a live face. | Final DENY (deny_kind=spoof) | no | yes | challenge, passive |
| last | I cannot see a face. | Final DENY (deny_kind=no_face) | no | yes | challenge, passive |
| last | Access denied. | Final DENY (deny_kind=uncertain or challenge_fail) | no | yes | challenge, passive |
| after uncertain+match, per C1 step | Look left | Challenge 1 prompt (LOOK_LEFT), blocking before move window | yes | yes | challenge |
| after uncertain+match, per C1 step | Look right | Challenge 1 prompt (LOOK_RIGHT), blocking before move window | yes | yes | challenge |
| 1 | Enrollment started. Look at the camera. | Press E live enroll: Live enroll timeline t=0 | yes | yes | enroll |
| 2 | Slowly turn your head a little to the left. | Press E live enroll: Live enroll timeline t=5s | yes | yes | enroll |
| 3 | Now slowly turn a little to the right. | Press E live enroll: Live enroll timeline t=10s | yes | yes | enroll |
| 4 | Now look straight at the camera. | Press E live enroll: Live enroll timeline t=15s | yes | yes | enroll |
| — | Please move closer. | Press E live enroll: Enroll stall / failure guidance | yes | yes | enroll |
| — | Only one person, please. | Press E live enroll: Enroll failure (multi-face) | yes | yes | enroll |
| — | Please face the camera. | Press E live enroll: Enroll failure (no face) | yes | yes | enroll |
| — | Please keep your face in view. | Press E live enroll: Enroll stall guidance | yes | yes | enroll |
| — | Please try again. | Press E live enroll: After enroll failure reason | yes | yes | enroll |
| last | You are registered. Welcome, <name>. | Press E live enroll: Enroll success (replaces ENROLL_PHRASE_SUCCESS) | yes | yes | enroll |

## Typical challenge attempt order

1. Neck center (silent, `--camera robot` only, once per attempt).
2. Please look at the camera.
3. PAD collection / routing (silent).
4. On RETRY: Please look at the camera.
5. On UNCERTAIN+MATCH: Challenge 1 — Look left / Look right (per `--c1-steps`).
6. Optional recenter: I cannot see you clearly…
7. Final ACCEPT or DENY phrase (once per attempt).

Passive mode skips step 5. Enrollment (E key) uses the enroll phrases only.
