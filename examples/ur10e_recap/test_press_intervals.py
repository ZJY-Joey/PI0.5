"""Offline RECAP controls, recorded events, Excel and policy-window filtering. No devices."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ur_capture.recap_record import Trial

from examples.ur10e_basket.manual_chunk_ur10e import _TerminalSpaceStopper
from examples.ur10e_recap.test_excel import read_book
from openpi.training.recap.real import review


class PressIntervalTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.now = 1_000_000_000
        self.keys = _TerminalSpaceStopper()
        self.keys._fd, self.writer = os.pipe()
        self.addCleanup(os.close, self.writer)
        self.addCleanup(os.close, self.keys._fd)

    def start(self, origin="real"):
        meta = {
            "training_config": "v4_mix",
            "checkpoint_dir": "/weights/mix/4000",
            "model_sha256": "a" * 64,
            "norm_stats_sha256": "d" * 64,
            "rtc_mode": "v2",
            "rtc_denoise_steps": 10,
        }
        self.trial = Trial(
            self.root, "S01", "train", meta, "task", [0] * 6, list, 20, 900,
            operator="test", origin=origin, clock=lambda: self.now,
        )
        self.trial.chunks = [{"chunk_id": 1, "status": "started", "active_ns": None}]
        self.keys.on_hard_press = self.trial.toggle_hard_press

    @staticmethod
    def stamp(i):
        return 1_000_000_000 + (i + 1) * 33_333_333

    def type_at(self, i, keys, camera=None):
        self.now = self.stamp(i) + 1
        self.trial.live_frame = 4000 + i if camera is None else camera
        os.write(self.writer, keys)
        self.assertEqual(self.keys.space_pressed(), b" " in keys)

    def emit(self, count, human=False):
        t = self.trial
        for i in range(len(t.traces), count):
            ts = self.stamp(i)
            t.ack({
                "kind": "trace", "command_id": i, "source": "human" if human else "model",
                "timestamp_ns": ts, "observation_ns": ts - 1, "feedback_ns": ts + 1,
                "session": "fixture", "chunk_id": 1, "action_index": i % 50,
                "state": [0] * 7, "applied": [0.2] * 7,
            })
        self.now = self.stamp(count)

    def finish(self):
        t = self.trial
        t.ack({"kind": "closed", "count": len(t.traces), "dropped": 0})
        t.save("stop")
        self.assertIsNone(t.outcome["control_error"])
        return Trial.pending(t.folder)

    def test_paired_keys_and_training_boundaries(self):
        self.start()
        # Control receipts can arrive after keyboard input. Camera sequence numbers are unrelated.
        self.type_at(60, b"i")
        self.type_at(65, b"I")
        self.type_at(127, b"ii ")
        self.emit(180)
        t = self.finish()
        self.assertEqual(t.outcome["hard_press_intervals"], [[60, 65], [127, 127]])
        self.assertFalse(t.outcome["hard_press_auto_closed"])
        events = [json.loads(line) for line in (t.folder / "events.jsonl").read_text().splitlines()]
        edges = [e for e in events if e["event_type"].startswith("hard_press_")]
        self.assertEqual([e["control_frame"] for e in edges], [60, 65, 127, 127])
        self.assertEqual(edges[0]["evidence_frame"], 4060)
        self.assertIsNone(t.outcome["first_failure_frame"])
        with patch("builtins.input", side_effect=["y"]):
            t.prompt_review()
        result = json.loads((t.folder / "outcome.json").read_text())
        self.assertTrue(result["reported_success"])
        self.assertFalse(result["autonomous_success"] or result["assisted_success"])
        self.assertEqual(result["review_label"], "硬摁")
        sheet = read_book(self.root / "RECAP实验记录.xlsx")[0]
        self.assertEqual(sheet["AD2"], "60–65 / 127–127")
        human = np.zeros(180, dtype=bool)
        signals = review.review_signals(t.folder, result, self.stamp(np.arange(180)), human)
        self.assertIsNone(signals["failure_at"])
        row = dict(review=signals, length=180, success=False, terminal_reason="stop", corrections_approved=True)
        review.verify_review(row, human)
        for i in (10, 66, 77, 128):
            self.assertIsNone(review.exclusion(row, i, False))
        for i in (11, 65, 78, 127):
            for manual in (False, True):
                self.assertEqual(review.exclusion(row, i, manual), "hard_press")

    def test_automatic_end_and_deferred_review(self):
        self.start()
        self.type_at(51, b"i")
        self.emit(80)
        t = self.finish()
        self.assertEqual(t.outcome["hard_press_intervals"], [[51, 79]])
        self.assertTrue(t.outcome["hard_press_auto_closed"])
        with patch("builtins.input", return_value=""):
            t.prompt_review()
        self.assertEqual(t.folder.parent.name, "pending")
        Trial.pending(t.folder).review(True, failure="干净")
        sheet = read_book(self.root / "RECAP实验记录.xlsx")[0]
        self.assertEqual(sheet["AD2"], "51–79（含自动收尾）")
        self.assertEqual(sheet["I2"], "硬摁")

    def test_takeover_splits_model_and_human(self):
        self.start()
        self.type_at(50, b"ifh")
        self.assertTrue(self.keys.takeover and self.keys.flag)
        self.emit(61)
        self.trial.ack({"kind": "held", "dropped": 0})
        self.assertFalse(self.trial.hard_press_open)
        self.now += 2
        self.trial.ack({"kind": "manual_ready"})
        self.type_at(74, b"i")
        self.type_at(83, b"i")
        self.emit(130, human=True)
        t = self.finish()
        self.assertEqual(t.outcome["hard_press_intervals"], [[50, 60], [74, 83]])
        self.assertTrue(t.outcome["hard_press_auto_closed"])
        t.review(True, approve=True)
        self.assertFalse(t.outcome["assisted_success"])
        self.assertTrue(t.outcome["corrections_approved"])

    def test_prestart_pair_does_not_mark_frame_zero(self):
        self.start()
        self.type_at(-1, b"ii")
        self.emit(81)
        t = self.finish()
        self.assertEqual(t.outcome["hard_press_intervals"], [])
        with patch("builtins.input", side_effect=["y", "3"]):
            t.prompt_review()
        self.assertEqual(t.outcome["review_label"], "碰沿")
        self.assertTrue(t.outcome["autonomous_success"])

    def test_simulator_clock_and_recovery(self):
        self.start("mujoco")
        self.type_at(15, b"i", camera=14)
        self.emit(92)
        self.assertEqual(self.trial._press_intervals(), ([[14, 91]], True))
        self.type_at(28, b"i", camera=27)
        t = self.finish()
        self.assertEqual(t.outcome["hard_press_intervals"], [[14, 27]])
        sheet = read_book(self.root / "MuJoCo演练记录.xlsx")[0]
        self.assertEqual(sheet["Z2"], "14–27")

    def test_legacy_schema_and_invalid_bounds(self):
        self.assertEqual(review.press_intervals({}, 100), [])
        for invalid in (None, [0], [[1, 0]], [[-1, 10]], [[42, 100]], [[False, 50]]):
            with self.assertRaises(ValueError):
                review.press_intervals({"hard_press_intervals": invalid}, 100)

    def test_plain_inference(self):
        os.write(self.writer, b"iI")
        self.assertFalse(self.keys.space_pressed())
        self.assertFalse(self.keys.takeover or self.keys.flag or self.keys.confirm)
        os.write(self.writer, b" ")
        self.assertTrue(self.keys.space_pressed())


if __name__ == "__main__":
    unittest.main()
