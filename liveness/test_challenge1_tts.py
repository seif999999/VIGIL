"""Laptop TTS queue behaviour (fake engine, no SAPI)."""

from __future__ import annotations

import threading
import time
import unittest

import challenge1_tts as tts


def _make(slow: float = 0.0) -> tts._LaptopSpeech:
    """Build a worker whose engine is a fake; bypass real engine init."""
    spoken: list[str] = []
    gate = threading.Event()

    class Fake(tts._LaptopSpeech):
        def _init_engine(self):  # type: ignore[override]
            return object(), "fake"

        def _speak_on_engine(self, engine, name, text):  # type: ignore[override]
            gate.wait(timeout=5.0)
            spoken.append(text)

    inst = Fake()
    inst.spoken = spoken  # type: ignore[attr-defined]
    inst.gate = gate  # type: ignore[attr-defined]
    return inst


class LaptopQueueTests(unittest.TestCase):
    def test_purge_drains_queue_and_releases_blocking_waiter(self) -> None:
        inst = _make()
        try:
            inst.speak("first", blocking=False)  # worker blocks on gate
            time.sleep(0.2)
            released = threading.Event()

            def _blk() -> None:
                inst.speak("blocked", blocking=True)
                released.set()

            threading.Thread(target=_blk, daemon=True).start()
            inst.speak("queued", blocking=False)
            time.sleep(0.1)
            inst.purge()
            self.assertTrue(released.wait(timeout=2.0))
            self.assertTrue(inst._q.empty())
            inst.gate.set()
            time.sleep(0.3)
            self.assertEqual(inst.spoken, ["first"])
            self.assertTrue(inst.idle())
        finally:
            inst.gate.set()
            inst.shutdown()

    def test_stale_nonblocking_dropped_blocking_kept(self) -> None:
        inst = _make()
        try:
            inst.speak("first", blocking=False)
            time.sleep(0.2)
            inst.speak("stale", blocking=False)
            res: list[bool] = []

            def _blk() -> None:
                inst.speak("must", blocking=True)
                res.append(True)

            t = threading.Thread(target=_blk, daemon=True)
            t.start()
            time.sleep(tts.LAPTOP_TTS_MAX_QUEUE_WAIT_S + 0.3)
            inst.gate.set()
            t.join(timeout=3.0)
            time.sleep(0.2)
            self.assertEqual(inst.spoken, ["first", "must"])
            self.assertEqual(res, [True])
        finally:
            inst.gate.set()
            inst.shutdown()

    def test_interrupt_without_instance_is_safe(self) -> None:
        tts.purge_laptop_speech()
        self.assertIsInstance(tts.laptop_speech_idle(), bool)


if __name__ == "__main__":
    unittest.main()
