"""Challenge 1 identity-continuity DIAGNOSTICS (log only; never affects decisions).

Goal (Seif, 2026-11-10): prove the face that turned during C1 is the same face
that matched before C1. Before choosing any gate we collect, per C1 frame:

- bbox centre jump / size ratio vs the previous C1 frame (spatial continuity)
- L2 to this session's own pre-C1 frontal embeddings (self-consistency)
- L2 to the expected identity's gallery vectors and the overall gallery NN

Thresholds are deliberately absent: they must come from genuine + swap data.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# Embed turned faces too (diagnostic only); pose limit of the auth path is 0.55.
DIAG_MAX_ABS_YAW = 1.5
DIAG_MIN_INTERVAL_S = 0.15


@dataclass
class _PhaseStats:
    n_frames: int = 0
    n_embed: int = 0
    max_center_jump_rel: float = 0.0
    min_size_ratio: float = math.inf
    max_size_ratio: float = 0.0
    l2_self: list[float] = field(default_factory=list)
    l2_expected: list[float] = field(default_factory=list)
    l2_side: list[float] = field(default_factory=list)
    nn_ids: dict[str, int] = field(default_factory=dict)
    max_abs_yaw: float = 0.0


def _fmt(v: float | None, nd: int = 3) -> str:
    return "None" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


class C1ContinuityProbe:
    def __init__(
        self,
        *,
        reference_embeddings: list[Any],
        enrollment_index: dict[str, Any] | None,
        expected_identity: str | None,
        onnx_fwd: Any,
        log_fn: Callable[[str], None] = print,
        min_interval_s: float = DIAG_MIN_INTERVAL_S,
        clock: Callable[[], float] = time.perf_counter,
        embed_fn: Callable[..., tuple[Any, Any, Any, Any]] | None = None,
        turned_reference: dict[str, list[Any]] | None = None,
    ) -> None:
        self._ref = (
            np.asarray([np.asarray(e, dtype=np.float64).reshape(-1) for e in reference_embeddings])
            if reference_embeddings
            else None
        )
        self._turned: dict[str, np.ndarray | None] = {}
        for _side in ("left", "right"):
            rows = (turned_reference or {}).get(_side) or []
            self._turned[_side] = (
                np.asarray(
                    [np.asarray(e, dtype=np.float64).reshape(-1) for e in rows]
                )
                if len(rows)
                else None
            )
        self._matrices: dict[str, np.ndarray] = (
            (enrollment_index or {}).get("matrices") or {}
        )
        self._expected = expected_identity
        self._onnx_fwd = onnx_fwd
        self._log = log_fn
        self._min_interval_s = float(min_interval_s)
        self._clock = clock
        self._embed_fn = embed_fn
        self._last_embed_t: float | None = None
        self._prev_box: tuple[float, float, float, float] | None = None
        self._stats: dict[str, _PhaseStats] = {}
        self._frame_i = 0

    def _embed(self, frame: Any, landmarks: Any) -> Any:
        fn = self._embed_fn
        if fn is None:
            from research_facenet_scrfd_align import embed_with_scrfd_align

            fn = embed_with_scrfd_align
        emb, _aligned, _ms, err = fn(
            frame, landmarks, onnx_fwd=self._onnx_fwd, max_abs_yaw=DIAG_MAX_ABS_YAW
        )
        if emb is None or err:
            return None
        return np.asarray(emb, dtype=np.float64).reshape(-1)

    def observe(
        self,
        frame: Any,
        det: Any,
        *,
        phase: str,
        yaw: float | None,
    ) -> None:
        """Feed one C1 frame. Never raises (diagnostics must not break C1)."""
        try:
            self._observe(frame, det, phase=phase, yaw=yaw)
        except Exception as exc:  # noqa: BLE001
            self._log(f"C1_CONT probe error: {exc}")

    def _observe(self, frame: Any, det: Any, *, phase: str, yaw: float | None) -> None:
        self._frame_i += 1
        st = self._stats.setdefault(phase, _PhaseStats())
        st.n_frames += 1
        if yaw is not None:
            st.max_abs_yaw = max(st.max_abs_yaw, abs(float(yaw)))
        if int(getattr(det, "face_count", 0)) != 1:
            self._prev_box = None
            return
        f0 = det.faces[0]
        box = (float(f0.x1), float(f0.y1), float(f0.x2), float(f0.y2))
        w = max(1.0, box[2] - box[0])
        h = max(1.0, box[3] - box[1])
        jump_rel: float | None = None
        size_ratio: float | None = None
        if self._prev_box is not None:
            pw = max(1.0, self._prev_box[2] - self._prev_box[0])
            ph = max(1.0, self._prev_box[3] - self._prev_box[1])
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            pcx = (self._prev_box[0] + self._prev_box[2]) / 2
            pcy = (self._prev_box[1] + self._prev_box[3]) / 2
            # centre jump relative to previous face width (scale-free)
            jump_rel = math.hypot(cx - pcx, cy - pcy) / pw
            size_ratio = (w * h) / (pw * ph)
            st.max_center_jump_rel = max(st.max_center_jump_rel, jump_rel)
            st.min_size_ratio = min(st.min_size_ratio, size_ratio)
            st.max_size_ratio = max(st.max_size_ratio, size_ratio)
        self._prev_box = box

        now = self._clock()
        if self._last_embed_t is not None and now - self._last_embed_t < self._min_interval_s:
            return
        self._last_embed_t = now
        lm = getattr(f0, "landmarks", None)
        if lm is None:
            return
        emb = self._embed(frame, lm)
        if emb is None:
            self._log(
                f"C1_CONT frame={self._frame_i} phase={phase} yaw={_fmt(yaw)} "
                f"jump_rel={_fmt(jump_rel)} size_ratio={_fmt(size_ratio)} embed=FAILED"
            )
            return
        st.n_embed += 1
        l2_self_med: float | None = None
        l2_self_min: float | None = None
        if self._ref is not None and len(self._ref):
            d = np.linalg.norm(self._ref - emb, axis=1)
            l2_self_med = float(np.median(d))
            l2_self_min = float(d.min())
            st.l2_self.append(l2_self_med)
        side: str | None = None
        l2_side_med: float | None = None
        l2_side_min: float | None = None
        if yaw is not None and abs(float(yaw)) >= 0.05:
            side = "left" if float(yaw) > 0 else "right"
            tmat = self._turned.get(side)
            if tmat is not None:
                ds = np.linalg.norm(tmat - emb, axis=1)
                l2_side_med = float(np.median(ds))
                l2_side_min = float(ds.min())
                st.l2_side.append(l2_side_med)
        l2_exp: float | None = None
        if self._expected and self._expected in self._matrices:
            l2_exp = float(np.linalg.norm(self._matrices[self._expected] - emb, axis=1).min())
            st.l2_expected.append(l2_exp)
        nn_id: str | None = None
        nn_l2 = math.inf
        for ident, mat in self._matrices.items():
            dmin = float(np.linalg.norm(mat - emb, axis=1).min())
            if dmin < nn_l2:
                nn_l2, nn_id = dmin, ident
        if nn_id is not None:
            st.nn_ids[nn_id] = st.nn_ids.get(nn_id, 0) + 1
        self._log(
            f"C1_CONT frame={self._frame_i} phase={phase} yaw={_fmt(yaw)} "
            f"jump_rel={_fmt(jump_rel)} size_ratio={_fmt(size_ratio)} "
            f"L2_self_med={_fmt(l2_self_med)} L2_self_min={_fmt(l2_self_min)} "
            f"side={side} L2_side_med={_fmt(l2_side_med)} L2_side_min={_fmt(l2_side_min)} "
            f"L2_expected={_fmt(l2_exp)} nn={nn_id}@{_fmt(nn_l2)} "
            f"emb_norm={_fmt(float(np.linalg.norm(emb)))}"
        )

    def summary(self) -> str:
        n_ref = 0 if self._ref is None else len(self._ref)
        n_l = 0 if self._turned.get("left") is None else len(self._turned["left"])
        n_r = 0 if self._turned.get("right") is None else len(self._turned["right"])
        parts = [
            f"C1_CONT_SUMMARY expected={self._expected} n_ref={n_ref} "
            f"n_turn_ref=left:{n_l}/right:{n_r}"
        ]
        for phase, st in self._stats.items():
            ls = st.l2_self
            le = st.l2_expected
            parts.append(
                f"[{phase} frames={st.n_frames} embeds={st.n_embed} "
                f"max_abs_yaw={_fmt(st.max_abs_yaw)} "
                f"max_jump_rel={_fmt(st.max_center_jump_rel)} "
                f"size_ratio={_fmt(st.min_size_ratio if st.n_frames > 1 else None)}.."
                f"{_fmt(st.max_size_ratio if st.n_frames > 1 else None)} "
                f"L2_self_med max={_fmt(max(ls) if ls else None)} "
                f"L2_side_med max={_fmt(max(st.l2_side) if st.l2_side else None)} "
                f"L2_expected max={_fmt(max(le) if le else None)} nn={st.nn_ids}]"
            )
        return " ".join(parts)
