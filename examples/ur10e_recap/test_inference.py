"""Offline startup and observation contracts. No model, ROS services or hardware required."""

# ruff: noqa: PT009, PT027
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile
import unittest
import zipfile

import numpy as np

from openpi.training.recap import PROMPT
from openpi.training.recap import real
from openpi.training.recap import sha256
from openpi.training.recap.real.infer import observation

LAUNCHER = Path(__file__).resolve().parents[1] / "ur10e_slot/start_tmux.sh"


def write_model(path, rank=16):
    tensors = {
        "action_in_proj.weight": [4, 32],
        "action_out_proj.weight": [32, 4],
        "q_proj.down.weight": [rank, 4],
        "q_proj.up.weight": [4, rank],
    }
    header = {}
    offset = 0
    for key, shape in tensors.items():
        end = offset + shape[0] * shape[1] * 4
        header[key] = {"shape": shape, "dtype": "F32", "data_offsets": [offset, end]}
        offset = end
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(len(data).to_bytes(8, "little") + data + bytes(offset))


class TestInference(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ckpt = Path(temp.name) / "round 2" / "500"
        self.norm = self.ckpt / "assets" / real.ASSET / "norm_stats.json"
        self.norm.parent.mkdir(parents=True)
        stats = {"q01": [-1] * 7, "q99": [1] * 7}
        self.norm.write_text(json.dumps({"norm_stats": {"state": stats, "actions": stats}}))
        self.source = self.ckpt / "sources.json"
        self.source.write_text(
            json.dumps(
                {
                    "config": real.CONFIG,
                    "norm_sha256": sha256(self.norm),
                    "lora": {"rank": 16, "alpha": 32},
                    "rtc_max_delay": 15,
                }
            )
        )
        self.model = self.ckpt / "model.safetensors"
        write_model(self.model)

    def check(self, *args, ok=False):
        result = subprocess.run(
            ["bash", str(LAUNCHER), "--check", "--checkpoint", str(self.ckpt), *args],
            env={"PATH": os.environ["PATH"], "HOME": str(self.ckpt), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr + result.stdout)
        return result.stdout

    def test_positive_v2_without_recording(self):
        output = self.check(ok=True)
        for line in (
            f"config={real.CONFIG}",
            "default_advantage=positive",
            "rtc=v2",
            "rtc_denoise_steps=10",
            "recap=off",
        ):
            self.assertIn(line, output.splitlines())
        self.check("--config", "pi05_ur10e_yellow_v5_recap")
        self.check("--rtc-version", "v1")
        self.check("--prompt", PROMPT + " Advantage: positive")

    def test_incomplete_or_incompatible_model(self):
        self.model.write_bytes(self.model.read_bytes()[:-1])
        self.check()
        write_model(self.model, rank=8)
        self.check()
        write_model(self.model)
        self.source.unlink()
        self.check("--config", real.CONFIG)

    def test_wrong_normalization_and_transfer_in_progress(self):
        original = self.norm.read_text()
        self.norm.write_text(original + " ")
        self.check()
        self.norm.write_text(original)
        self.ckpt = self.ckpt.rename(self.ckpt.with_suffix(".partial"))
        self.check()

    def test_v5_still_resolves(self):
        self.norm.rename(self.ckpt / "norm_stats.json")
        target = self.ckpt / "assets/yellow_v5/train"
        target.mkdir(parents=True)
        (self.ckpt / "norm_stats.json").rename(target / "norm_stats.json")
        self.source.write_text(json.dumps({"config": "pi05_ur10e_yellow_v5_recap"}))
        self.assertIn("config=pi05_ur10e_yellow_v5_recap", self.check(ok=True))

    def test_v2_collection_metadata_matches_normalization(self):
        self.source.unlink()
        for variant, suffix in (
            ("rtc_52_12_12_action_expert", "_rtc_52_12_12"),
            ("rtc_full76_vlm_lora_from_base", "_rtc_full76"),
            ("vlm_lora", "_all"),
            ("vlm_lora_from_base", ""),
        ):
            with self.subTest(variant=variant):
                config = "pi05_ur10e_yellow_block_slot1_" + variant
                with zipfile.ZipFile(self.ckpt / "metadata.pt", "w") as archive:
                    archive.writestr("archive/data.pkl", pickle.dumps({"name": config}))
                self.check()  # A different policy's normalization cannot be reused.
                asset = "ur10e_yellow_block_slot_20261210" + suffix
                target = self.ckpt / "assets" / asset / "train/norm_stats.json"
                target.parent.mkdir(parents=True)
                target.write_bytes(self.norm.read_bytes())
                self.assertIn(f"config={config}", self.check(ok=True))
                self.check("--config", real.CONFIG)

    def test_prefix_and_frame_contract(self):
        path = self.ckpt / "frame.npz"
        rgb = np.zeros((168, 224, 3), np.uint8)
        obs = {"image": rgb, "wrist_image": rgb, "state": np.zeros(7)}
        np.savez(path, **obs)
        self.assertEqual(observation(path)["prompt"], PROMPT)
        np.savez(path, **obs, prefix_actions=np.zeros((5, 7)), prefix_delay=5)
        self.assertEqual(observation(path)["prefix_delay"], 5)
        for overrides in (
            {"prefix_delay": 1},
            {"prefix_actions": np.zeros((2, 7)), "prefix_delay": 1},
            {"prefix_actions": np.zeros((16, 7)), "prefix_delay": 16},
            {"image": rgb.astype(np.float32)},
            {"state": np.full(7, np.nan)},
        ):
            np.savez(path, **(obs | overrides))
            with self.assertRaises(ValueError):
                observation(path)


if __name__ == "__main__":
    unittest.main()
