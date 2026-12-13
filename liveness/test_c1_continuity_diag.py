"""C1 continuity probe: log-only metrics, never raises."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from c1_continuity_diag import C1ContinuityProbe


def _det(x1: float, y1: float, x2: float, y2: float, n: int = 1):
    face = SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2, landmarks=np.zeros((5, 2)))
    return SimpleNamespace(face_count=n, faces=[face] * n)


class C1ContinuityProbeTests(unittest.TestCase):
    def _probe(self, emb: list[float], *, embed_ok: bool = True, turned=None):
        self.lines: list[str] = []
        t = [0.0]

        def clock() -> float:
            t[0] += 1.0  # always past the embed interval
            return t[0]

        def embed_fn(frame, lm, *, onnx_fwd, max_abs_yaw):
            return (emb if embed_ok else None), None, 0.0, (None if embed_ok else "x")

        return C1ContinuityProbe(
            reference_embeddings=[[0.0, 0.0], [0.0, 2.0]],
            enrollment_index={
                "matrices": {
                    "user_1": np.array([[0.0, 0.0]]),
                    "user_2": np.array([[10.0, 0.0]]),
                }
            },
            expected_identity="user_1",
            onnx_fwd=None,
            log_fn=self.lines.append,
            clock=clock,
            embed_fn=embed_fn,
            turned_reference=turned,
        )

    def test_metrics_logged(self) -> None:
        p = self._probe([3.0, 0.0])
        p.observe(None, _det(0, 0, 100, 100), phase="WAIT_MOVE", yaw=0.0)
        p.observe(None, _det(50, 0, 150, 100), phase="WAIT_MOVE", yaw=0.4)
        last = self.lines[-1]
        self.assertIn("jump_rel=0.500", last)
        self.assertIn("size_ratio=1.000", last)
        # median of [3.0, sqrt(13)=3.606]
        self.assertIn("L2_self_med=3.303", last)
        self.assertIn("L2_expected=3.000", last)
        self.assertIn("nn=user_1@3.000", last)
        s = p.summary()
        self.assertIn("WAIT_MOVE frames=2 embeds=2", s)
        self.assertIn("max_abs_yaw=0.400", s)

    def test_turned_reference_side_logged(self) -> None:
        turned = {"left": [[3.0, 1.0], [3.0, 3.0]], "right": [[-3.0, 0.0]]}
        p = self._probe([3.0, 0.0], turned=turned)
        p.observe(None, _det(0, 0, 100, 100), phase="WAIT_MOVE", yaw=0.3)
        self.assertIn("side=left", self.lines[-1])
        self.assertIn("L2_side_med=2.000", self.lines[-1])
        self.assertIn("L2_side_min=1.000", self.lines[-1])
        p.observe(None, _det(0, 0, 100, 100), phase="WAIT_MOVE", yaw=-0.3)
        self.assertIn("side=right", self.lines[-1])
        self.assertIn("L2_side_med=6.000", self.lines[-1])
        p.observe(None, _det(0, 0, 100, 100), phase="WAIT_MOVE", yaw=0.01)
        self.assertIn("side=None L2_side_med=None", self.lines[-1])
        s = p.summary()
        self.assertIn("n_turn_ref=left:2/right:1", s)
        self.assertIn("L2_side_med max=6.000", s)

    def test_no_turned_reference(self) -> None:
        p = self._probe([3.0, 0.0], turned=None)
        p.observe(None, _det(0, 0, 100, 100), phase="WAIT_MOVE", yaw=0.3)
        self.assertIn("side=left L2_side_med=None", self.lines[-1])
        self.assertNotIn("probe error", self.lines[-1])
        self.assertIn("n_turn_ref=left:0/right:0", p.summary())

    def test_multi_face_resets_box(self) -> None:
        p = self._probe([0.0, 0.0])
        p.observe(None, _det(0, 0, 100, 100), phase="HOLD", yaw=0.0)
        p.observe(None, _det(0, 0, 100, 100, n=2), phase="HOLD", yaw=0.0)
        p.observe(None, _det(500, 0, 600, 100), phase="HOLD", yaw=0.0)
        self.assertIn("jump_rel=None", self.lines[-1])

    def test_embed_failure_logged(self) -> None:
        p = self._probe([0.0, 0.0], embed_ok=False)
        p.observe(None, _det(0, 0, 100, 100), phase="HOLD", yaw=0.6)
        self.assertIn("embed=FAILED", self.lines[-1])

    def test_never_raises(self) -> None:
        p = self._probe([0.0, 0.0])
        p.observe(None, SimpleNamespace(face_count=1, faces=[]), phase="HOLD", yaw=None)
        self.assertIn("probe error", self.lines[-1])


if __name__ == "__main__":
    unittest.main()
