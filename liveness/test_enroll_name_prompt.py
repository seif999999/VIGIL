"""Unit tests for the live-enroll name popup (prompt_live_enroll_name_on_window)."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import live_research_e2e_auth as runner


class _FakeCap:
    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)


def _keys(seq):
    it = iter(seq)

    def poll(_delay_ms: int) -> int:
        try:
            k = next(it)
        except StopIteration:
            return 27  # Esc safety stop
        return ord(k) if isinstance(k, str) else k

    return poll


def _run(seq, existing=frozenset(), interrupt=lambda: False):
    with mock.patch.object(runner.cv2, "imshow"), mock.patch.object(
        runner, "preview_window_closed", return_value=False
    ):
        return runner.prompt_live_enroll_name_on_window(
            cap=_FakeCap(),
            window="w",
            existing_names=set(existing),
            poll_key=_keys(seq),
            interrupt_check=interrupt,
        )


BS, ENTER, ESC = 8, 13, 27


class EnrollNamePromptTest(unittest.TestCase):
    def test_field_is_empty_on_first_render(self):
        with mock.patch.object(runner, "_draw_live_enroll_name_popup") as draw:
            self.assertIsNone(_run([ESC]))
        self.assertEqual(draw.call_args.kwargs["name"], "")

    def test_typed_name_without_clearing(self):
        self.assertEqual(_run(list("Seif") + [ENTER]), "Seif")

    def test_session_keys_are_plain_text(self):
        self.assertEqual(_run(list("qrdc") + [ENTER]), "qrdc")

    def test_disallowed_chars_ignored(self):
        self.assertEqual(_run(list("A!@B") + [ENTER]), "AB")

    def test_esc_cancels(self):
        self.assertIsNone(_run(list("x") + [ESC]))

    def test_duplicate_blocks_then_esc(self):
        self.assertIsNone(_run(list("Seif") + [ENTER, ESC], existing={"Seif"}))

    def test_duplicate_then_fix(self):
        seq = list("Seif") + [ENTER] + list("2") + [ENTER]
        self.assertEqual(_run(seq, existing={"Seif"}), "Seif2")

    def test_empty_falls_back_to_auto_name(self):
        self.assertEqual(_run([BS, ENTER], existing={"user_1"}), "user_2")

    def test_interrupt_returns_none(self):
        self.assertIsNone(_run([], interrupt=lambda: True))


if __name__ == "__main__":
    unittest.main()
