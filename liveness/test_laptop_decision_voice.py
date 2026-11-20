"""Webcam mode speaks the same decision phrases as the robot (LaptopTtsWorker)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from robot_voice import LaptopTtsWorker, RobotVoiceController


class LaptopDecisionVoiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spoken: list[tuple[str, bool]] = []
        worker = LaptopTtsWorker(
            lambda text, blocking=False: self.spoken.append((text, blocking))
        )
        self.voice = RobotVoiceController(worker)
        self.attempt = SimpleNamespace(attempt_id="a1", pad_n_valid=30)

    def test_accept_spoken_once(self) -> None:
        self.voice.on_final(self.attempt, "ACCEPT", "post_c1_fusion_gesture_ok_not_spoof_match")
        self.voice.on_final(self.attempt, "ACCEPT", "post_c1_fusion_gesture_ok_not_spoof_match")
        self.assertEqual(self.spoken, [("Access granted. Welcome.", False)])

    def test_deny_spoken(self) -> None:
        self.voice.on_final(self.attempt, "DENY", "unknown_identity")
        self.assertEqual(len(self.spoken), 1)
        self.assertTrue(self.spoken[0][0])

    def test_attempt_start_spoken_once(self) -> None:
        self.voice.on_attempt_start(self.attempt)
        self.voice.on_attempt_start(self.attempt)
        self.assertEqual(len(self.spoken), 1)

    def test_shutdown_noop(self) -> None:
        self.voice.shutdown()


if __name__ == "__main__":
    unittest.main()
