"""Offline handshake and RECAP tests for native OpenPI (no controller or model)."""

import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ur_capture.recap_record import Trial, validate_server
from scripts import serve_policy


CONFIG = "pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base"


class OpenPIClock(unittest.TestCase):
    def args(self, **opts):
        return serve_policy.Args(policy=serve_policy.Checkpoint(CONFIG, "/tmp/demo"), rtc=True, **opts)

    def test_clock_and_record(self):
        args = self.args(control_hz=60)
        server = SimpleNamespace(metadata={"execution_horizon": 20})
        with patch.dict(os.environ, {"PI05_RECAP_DIR": ""}):
            meta = serve_policy.build_policy_metadata(args, server)
        self.assertEqual(meta["execution_horizon"], 6)
        self.assertNotIn("rtc_queue", meta)
        self.assertEqual((meta["inference_hz"], meta["first_control_ticks"]), (7, 12))
        self.assertEqual(meta["lead_ticks"], [9, 10])
        self.assertEqual(meta["prefix_frames"], 5)
        self.assertGreaterEqual(meta["rtc_training_max_delay"], 5)
        self.assertEqual(meta["checkpoint_file"], "model.safetensors")
        with patch.dict(os.environ, dict(PI05_CHECKPOINT="/tmp/demo", PI05_POLICY_CONFIG=CONFIG,
                                         PI05_RTC_VERSION="v2", PI05_SLOT_CONTROL_HZ="60")):
            validate_server(meta)
            for bad in [dict(policy_control_hz=30), dict(prefix_frames=4), dict(lead_ticks=[8, 9])]:
                with self.assertRaises(RuntimeError):
                    validate_server({**meta, **bad})
        meta.update(model_sha256="a"*64, norm_stats_sha256="c"*64)
        with tempfile.TemporaryDirectory() as tmp:
            trial = Trial(Path(tmp), "A", "val", meta, "insert", np.zeros(6), np.array, 6, 900, origin="sim")
            self.assertEqual(trial.meta["policy_control_hz"], 60)
            self.assertEqual(trial.meta["recording_hz"], 30)
            self.assertEqual(trial.meta["timeout_s"], 30)
            self.assertNotIn("base_weights_sha256", trial.meta)

    def test_native_and_invalid(self):
        with patch.dict(os.environ, {"PI05_RECAP_DIR": ""}):
            meta = serve_policy.build_policy_metadata(self.args(), SimpleNamespace(metadata={"execution_horizon":20}))
        self.assertEqual(meta.get("policy_control_hz", 30), 30)
        self.assertEqual(meta["execution_horizon"], 20)
        for opts in (dict(control_hz=60, rtc_version="v1"), dict(control_hz=90)):
            with self.assertRaises(ValueError):
                serve_policy.create_policy(self.args(**opts))
