# VIGIL

Trusted-camera facial authentication research prototype.

**Working branch (local):** `updated-implementation` — HMAC/SCRFD + ONNX FasNet + ONNX FaceNet-128.

## Pipeline

```
Trusted capture → HMAC sign → HMAC verify → SCRFD (exactly one face)
  → FasNet MiniFASNet ensemble (ONNX default; TF fallback)
  → FaceNet-128 (same-weight ONNX default when exported; TF fallback)
  → ACCEPT only if REAL and recognized
```

Legacy comparison path (unchanged): SCRFD → **anti-spoof-mn3** → provisional demo policy (not identity auth).

**Reproducible ONNX setup:** see `liveness/SETUP_ONNX_AUTH.md` (model paths, FaceNet export, backend env vars).

## Modules

| Folder | Role |
|--------|------|
| `hmac/` | HMAC-SHA256 frame packages, trusted capture, TCP verifier |
| `face_detection/` | SCRFD-2.5G_KPS face count gate |
| `liveness/` | mn3 baseline + FasNet/FaceNet experimental auth |
| `webots/` | Simulation capture bridge |

## Setup

1. Generate HMAC key (never commit):
   ```text
   cd hmac
   python keygen.py
   ```
2. Download SCRFD + mn3 weights (`face_detection/models/MODEL_INFO.txt`, `liveness/models/MODEL_INFO.txt`).
3. Friend-auth Python deps (operational venv — **not** research `.venv_fsfm`):
   ```text
   cd liveness
   python -m venv .venv_auth
   .venv_auth\Scripts\pip install -r requirements-friend-auth.txt
   ```
4. Export FaceNet ONNX once (same DeepFace weights):
   ```text
   .venv_auth\Scripts\python convert_facenet_to_onnx.py
   ```
   Output: `liveness/data/facenet_onnx/facenet128_deepface_vigil.onnx` (gitignored).  
   FasNet ONNX + FaceNet H5 download into `~/.deepface/weights/` on first use.

## Enroll

**Production / HMAC path** (photo-based JSON, local only):

```text
cd liveness
.venv_auth\Scripts\python enroll_identity.py --identity <name> --camera 0 --count 5
```

File: `liveness/data/enrollments.json` (gitignored).

**Research E2E + Webots demo** uses live enroll only — `liveness/data/identity_calibration/enrollments_live.json` (auto-loaded; press **E** in `live_research_e2e_auth.py`). Euclidean threshold **9.0** (`UNVALIDATED_FRIEND_THRESHOLD`).

```text
cd liveness
.venv_auth\Scripts\python live_research_e2e_auth.py --camera 0 --webots-host 127.0.0.1 --webots-port 5020 --webots-preview --mode challenge --label REAL
```

See `webots/DEMO_WEBOTS.md`.

## LIVE integrated auth (HMAC)

Terminal A — verifier:

```text
cd hmac
python verifier_server.py --enable-friend-auth
```

Terminal B — trusted capture:

```text
cd hmac
python trusted_capture.py
```

Legacy mn3 visual baseline:

```text
python verifier_server.py --enable-visual-baseline
```

Direct camera demo (no HMAC — profiling only):

```text
cd liveness
.venv_auth\Scripts\python live_friend_auth.py --camera 0
```

## Tests

```text
cd hmac
python tests.py
python integrated_visual_baseline_test.py

cd ..\liveness
.venv_auth\Scripts\python -m unittest test_auth_decision test_friend_auth_gates test_fasnet_onnx_parity test_facenet_onnx_parity test_fasnet_decision_policy test_challenge1 -q
python face_count_gate_test.py
python security_gate_test.py
```

Confirm ONNX backends (expect `onnx onnx` when FaceNet export exists):

```text
.venv_auth\Scripts\python -c "from facenet_backends import resolve_facenet_backend; from fasnet_liveness import resolve_fasnet_backend; print(resolve_facenet_backend(), resolve_fasnet_backend())"
```

## Security notes

- Perception runs **only** after HMAC `ACCEPT`.
- Zero / multiple faces → DENY (no largest-face fallback).
- Spoof / unknown identity / inference errors → DENY or UNCERTAIN (fail closed for ACCEPT).
- Do not commit secrets, face photos, embeddings, or large model weights.

## Research clutter

See `liveness/RESEARCH.md`. Research FAS experiments are retained for the thesis; they are not used for ACCEPT.
