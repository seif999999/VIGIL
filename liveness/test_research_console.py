"""Windows console encoding safety for research E2E logs."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from research_console import console_safe_text, e2e_print


class ConsoleSafeTextTests(unittest.TestCase):
    def test_arrow_and_dash_map_for_cp1252(self) -> None:
        raw = "active agg=median \u2192 UNKNOWN \u2014 path"
        safe = console_safe_text(raw, encoding="cp1252")
        self.assertNotIn("\u2192", safe)
        self.assertNotIn("\u2014", safe)
        self.assertIn("->", safe)
        safe.encode("cp1252")  # must not raise

    def test_e2e_print_does_not_raise_on_cp1252_stream(self) -> None:
        buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        # TextIOWrapper with strict still receives pre-sanitized text from e2e_print.
        with patch("research_console.sys.stdout", buf):
            e2e_print(
                "[E2E] INFO min would MATCH but active agg=median \u2192 UNKNOWN/DENY"
            )
        buf.seek(0)
        out = buf.read()
        self.assertIn("->", out)
        self.assertNotIn("\u2192", out)

    def test_attempt_log_survives_cp1252_stdout(self) -> None:
        from live_research_e2e_auth import AttemptState

        attempt = AttemptState()
        buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        with patch("research_console.sys.stdout", buf):
            attempt.log(
                "INFO identity_min_median_disagreement: min would MATCH but "
                "active agg=median -> UNKNOWN/DENY path under thr 9.0"
            )
        # Also exercise unicode that might still appear from older strings.
        with patch("research_console.sys.stdout", buf):
            attempt.log("arrow probe \u2192 done")
        self.assertTrue(any("arrow probe" in e for e in attempt.event_log))


if __name__ == "__main__":
    unittest.main()
