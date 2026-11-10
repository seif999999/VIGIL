"""ROBOT_VOICE_SCRIPT.md stays in sync with robot_voice_catalog."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from robot_voice import (
    PHRASE_ACCESS_DENIED,
    PHRASE_ATTEMPT_START,
    PHRASE_CANNOT_SEE,
    PHRASE_EMPTY_GALLERY,
    PHRASE_RECENTER,
    PHRASE_RETRY,
    enroll_success_phrase,
)
from robot_voice_catalog import (
    build_voice_catalog,
    catalog_phrases_unique,
    render_robot_voice_script_md,
)

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "ROBOT_VOICE_SCRIPT.md"


class RobotVoiceScriptTests(unittest.TestCase):
    def test_md_matches_catalog_render(self) -> None:
        expected = render_robot_voice_script_md()
        on_disk = MD_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            on_disk.strip(),
            expected.strip(),
            "Regenerate ROBOT_VOICE_SCRIPT.md from robot_voice_catalog.render_robot_voice_script_md()",
        )

    def test_no_face_minimal_phrase(self) -> None:
        from attempt_logger import DENY_NO_FACE
        from robot_voice import deny_phrase

        self.assertEqual(
            deny_phrase(
                detail="minimal",
                deny_kind=DENY_NO_FACE,
                reason="no_face",
                gallery_empty=False,
                pad_n_valid=0,
            ),
            PHRASE_CANNOT_SEE,
        )

    def test_empty_gallery_deny_phrase(self) -> None:
        from attempt_logger import DENY_OTHER
        from robot_voice import deny_phrase

        self.assertEqual(
            deny_phrase(
                detail="minimal",
                deny_kind=DENY_OTHER,
                reason="identity_unavailable",
                gallery_empty=True,
                pad_n_valid=8,
            ),
            PHRASE_EMPTY_GALLERY,
        )

    def test_catalog_contains_runtime_constants(self) -> None:
        phrases = catalog_phrases_unique()
        for required in (
            PHRASE_ATTEMPT_START,
            PHRASE_RETRY,
            PHRASE_RECENTER,
            PHRASE_ACCESS_DENIED,
            PHRASE_CANNOT_SEE,
            PHRASE_EMPTY_GALLERY,
            "Access granted. Welcome, <name>.",
            enroll_success_phrase("<name>"),
            "Look left",
            "Look right",
        ):
            self.assertIn(required, phrases, f"missing catalog phrase: {required!r}")

    def test_md_table_lists_every_catalog_phrase(self) -> None:
        md = MD_PATH.read_text(encoding="utf-8")
        for entry in build_voice_catalog():
            escaped = re.escape(entry.phrase)
            self.assertRegex(
                md,
                escaped,
                f"phrase not found in markdown table: {entry.phrase!r}",
            )


if __name__ == "__main__":
    unittest.main()
