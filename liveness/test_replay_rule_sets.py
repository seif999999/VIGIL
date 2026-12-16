"""Unit tests for replay_rule_sets (fixtures only)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from replay_rule_sets import (
    AttemptRef,
    corrected_labels,
    dedup_frames,
    parse_label_corrections,
    parse_session_row,
    read_record_c2_events,
    resolve_correction_key,
    result_from_run,
    summary_rows,
    validate_correction_keys,
    voice_replay_error_flags,
)


class LabelCorrectionTests(unittest.TestCase):
    def test_parse_and_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "label_corrections.txt"
            path.write_text(
                "47f8a7bf19274deeaad169ccd239cc90 14:19:24 -> SCREEN head_turn_replay seif\n",
                encoding="utf-8",
            )
            corr = parse_label_corrections(path)
            meta = {
                "labels": {
                    "scenario_label": "REAL",
                    "attack_type": "none",
                    "participant": "seif",
                }
            }
            scen, atk, part = corrected_labels(meta, "47f8a7bf19274deeaad169ccd239cc90", corr)
            self.assertEqual((scen, atk, part), ("SCREEN", "head_turn_replay", "seif"))
            meta["labels"]["participant"] = "friend"
            scen, atk, part = corrected_labels(meta, "missing", corr, day="20261209")
            self.assertEqual(part, "ramy")
            # 12-14 'friend' = unenrolled friends, not Ramy (day-scoped mapping).
            scen, atk, part = corrected_labels(meta, "missing", corr, day="20261214")
            self.assertEqual(part, "friend")
            meta["attempt_id"] = "2026-12-14T12:16:15.506411+00:00"
            scen, atk, part = corrected_labels(meta, "missing", corr)
            self.assertEqual(part, "friend")
            meta["attempt_id"] = "2026-12-09T10:00:00+00:00"
            scen, atk, part = corrected_labels(meta, "missing", corr)
            self.assertEqual(part, "ramy")

    def test_short_key_suffix_match(self) -> None:
        corr = {"d91db2a1": ("11:35:49", "PRINT", "print", "")}
        full = "d6802eb1b6ca4466acadbe6ad91db2a1"
        meta = {"labels": {"scenario_label": "SCREEN", "attack_type": "replay", "participant": "seif"}}
        scen, atk, part = corrected_labels(meta, full, corr)
        self.assertEqual((scen, atk), ("PRINT", "print"))
        self.assertEqual(part, "seif")

    def test_short_key_prefix_match(self) -> None:
        corr = {"47f8a7bf": ("14:19:24", "SCREEN", "head_turn_replay", "seif")}
        full = "47f8a7bf19274deeaad169ccd239cc90"
        meta = {"labels": {"scenario_label": "REAL", "attack_type": "none", "participant": "x"}}
        scen, atk, part = corrected_labels(meta, full, corr)
        self.assertEqual((scen, atk, part), ("SCREEN", "head_turn_replay", "seif"))

    def test_ambiguous_short_key_raises(self) -> None:
        corr = {"abc": ("00:00:00", "A", "none", "")}
        attempts = [
            AttemptRef("ffffabc", Path("."), "", {}),
            AttemptRef("abcbbbb", Path("."), "", {}),
        ]
        with self.assertRaises(ValueError):
            validate_correction_keys(attempts, corr)
        with self.assertRaises(ValueError):
            resolve_correction_key(
                "12ab34ab56",
                {"12ab": ("", "X", "none", ""), "ab56": ("", "Y", "none", "")},
            )


class C2ReplayMetaTests(unittest.TestCase):
    def test_read_sentence_and_onset_from_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp)
            events = [
                {"event": "c2_sentence_issued", "utc": "2026-12-09T13:25:02.882761+00:00", "sentence_id": 30},
                {"event": "c2_issued", "utc": "2026-12-09T13:25:02.890+00:00", "sentence_id": 30},
                {"event": "c2_response_start", "utc": "2026-12-09T13:25:09.742793+00:00"},
                {"event": "c2_response_end", "utc": "2026-12-09T13:25:13.672793+00:00"},
                {
                    "event": "c2_result",
                    "fail_reason": "pad_spoof",
                    "fields": {"c2_asr_text": "The cold wind was blowing over the city."},
                },
            ]
            (record / "events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n",
                encoding="utf-8",
            )
            meta = read_record_c2_events(record)
            self.assertEqual(meta["sentence_id"], 30)
            self.assertAlmostEqual(float(meta["original_onset_s"]), 6.853, places=2)
            self.assertEqual(meta["orig_asr_text"], "The cold wind was blowing over the city.")
            self.assertEqual(meta["live_c2_fail_reason"], "pad_spoof")

    def test_voice_error_flags(self) -> None:
        flags = voice_replay_error_flags(
            mode="voice_only",
            has_audio=False,
            c2_events={"sentence_id": 1},
            audio_path=None,
            lead_s=0.0,
        )
        self.assertEqual(flags, ["no_audio"])
        flags = voice_replay_error_flags(
            mode="voice_only",
            has_audio=True,
            c2_events={"sentence_id": None, "original_onset_s": 1.0},
            audio_path=None,
            lead_s=0.0,
        )
        self.assertIn("no_c2_issued", flags)
        self.assertIn("audio_offset_unknown", flags)
        self.assertEqual(
            voice_replay_error_flags(
                mode="voice_only",
                has_audio=True,
                c2_events={"sentence_id": 1, "original_onset_s": 6.0},
                audio_path=None,
                lead_s=0.5,
            ),
            [],
        )


class DedupTests(unittest.TestCase):
    def test_dedup_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = root / "rec"
            frames = record / "frames"
            frames.mkdir(parents=True)
            a = b"\xff\xd8\xff\xd9"
            b = b"\xff\xd8\xff\xd8"
            (frames / "000000.jpg").write_bytes(a)
            (frames / "000001.jpg").write_bytes(a)
            (frames / "000002.jpg").write_bytes(b)
            with (record / "frames.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(
                    fh,
                    fieldnames=["frame_idx", "perf_t", "utc", "phase", "c1_instruction", "c1_step", "c2_sentence_id"],
                )
                w.writeheader()
                w.writerow(
                    {
                        "frame_idx": "0",
                        "perf_t": "1.0",
                        "utc": "",
                        "phase": "x",
                        "c1_instruction": "",
                        "c1_step": "",
                        "c2_sentence_id": "",
                    }
                )
                w.writerow(
                    {
                        "frame_idx": "1",
                        "perf_t": "2.0",
                        "utc": "",
                        "phase": "x",
                        "c1_instruction": "",
                        "c1_step": "",
                        "c2_sentence_id": "",
                    }
                )
                w.writerow(
                    {
                        "frame_idx": "2",
                        "perf_t": "3.0",
                        "utc": "",
                        "phase": "x",
                        "c1_instruction": "",
                        "c1_step": "",
                        "c2_sentence_id": "",
                    }
                )
            out, kept, total = dedup_frames(record, root / "out", "abc")
            self.assertEqual((kept, total), (2, 3))
            self.assertTrue((out / "000000.jpg").read_bytes() == a)
            self.assertTrue((out / "000001.jpg").read_bytes() == b)
            rows = list(csv.DictReader((out / "frames.csv").open(encoding="utf-8", newline="")))
            self.assertEqual([r["frame_idx"] for r in rows], ["0", "1"])
            self.assertEqual([r["perf_t"] for r in rows], ["1.0", "3.0"])


class ParseAndSummaryTests(unittest.TestCase):
    def test_parse_session_and_result_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)
            session = {
                "mode": "random",
                "verdict_b2": "DENY",
                "verdict_b2_reason": "C1_FAIL",
                "verdict_plus": "ACCEPT",
                "verdict_plus_reason": "GESTURE_OK",
                "final_decision": "ACCEPT",
                "plus_first_fail_reason": "",
                "c1_step_results": [{"instruction": "LOOK_LEFT"}],
            }
            (log / "sessions_x.jsonl").write_text(json.dumps(session) + "\n", encoding="utf-8")
            parsed = parse_session_row(log)
            assert parsed is not None
            self.assertEqual(parsed["verdict_b2"], "DENY")
            attempt = AttemptRef("sid", Path(tmp), "20261209", {"mode": "random"})
            row = result_from_run(
                attempt=attempt,
                repeat_idx=0,
                scenario="SCREEN",
                attack_type="head_turn_replay",
                participant="seif",
                direction_original="LEFT",
                frames_kept=10,
                frames_total=20,
                log_dir=log,
                exit_code=0,
                run_seconds=1.5,
            )
            self.assertEqual(row["direction_replay"], "LEFT")
            self.assertEqual(row["verdict_b2"], "DENY")
            self.assertEqual(row["verdict_plus"], "ACCEPT")
            from research_thesis_rules import RULE_FAIL_COLUMNS
            from replay_rule_sets import RESULT_FIELDS

            for col in RULE_FAIL_COLUMNS:
                self.assertIn(col, RESULT_FIELDS)
                self.assertIn(col, row)

    def test_summary_bpcer_apcer(self) -> None:
        rows = [
            {
                "label": "REAL/none",
                "mode": "random",
                "attack_type": "none",
                "verdict_b2": "DENY",
                "verdict_plus": "ACCEPT",
                "error": "",
            },
            {
                "label": "SCREEN/head_turn_replay",
                "mode": "random",
                "attack_type": "head_turn_replay",
                "verdict_b2": "ACCEPT",
                "verdict_plus": "DENY",
                "error": "",
            },
        ]
        summary = summary_rows(rows)
        b2_genuine = next(r for r in summary if r["system"] == "B2" and r["scope"] == "genuine_bpcer" and r["label"] == "REAL/none")
        self.assertEqual((b2_genuine["accepted"], b2_genuine["total"]), ("1", "1"))
        s2_attack = next(
            r
            for r in summary
            if r["system"] == "S2+"
            and r["scope"] == "attack_apcer"
            and r["label"] == "SCREEN/head_turn_replay"
        )
        self.assertEqual((s2_attack["accepted"], s2_attack["total"]), ("0", "1"))


if __name__ == "__main__":
    unittest.main()