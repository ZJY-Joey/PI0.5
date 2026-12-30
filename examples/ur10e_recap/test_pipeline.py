"""Offline pipeline regression test. Uses synthetic recordings and a tiny policy; never connects to a robot."""
# ruff: noqa: PT009, PT027  # Keep this executable without pytest on the PPU image.

import csv
import dataclasses
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import av
import numpy as np
import safetensors.torch
import torch

from openpi.policies.ur10e_vegetable_policy import AdvantagePrompt
from openpi.shared import normalize
from openpi.training.config import get_config
from openpi.training.recap import DEFAULT_VALUE_LIMIT
from openpi.training.recap import PROMPT
from openpi.training.recap import audit
from openpi.training.recap import policy
from openpi.training.recap import preflight
from openpi.training.recap import prepare
from openpi.training.recap import read_json
from openpi.training.recap import sha256
from openpi.training.recap import value
from scripts import train_pytorch


class TinyAdapters(torch.nn.Module):
    def add_vlm_lora(self, *args):
        self.lora_scale = torch.nn.Parameter(torch.tensor(0.3))
        return [self.lora_scale]


class Probe(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self.scale = torch.nn.Parameter(torch.tensor(0.7))
        self.paligemma_with_expert = TinyAdapters()

    def train_action_expert_only(self):
        pass

    def sample_rtc_delay(self, n, device):
        return torch.full((n,), 5, device=device)

    def forward(self, observation, actions, *args, **kwargs):
        shift = getattr(self.paligemma_with_expert, "lora_scale", 0.0)
        return (actions[:, :, :7] * self.scale + shift).square()

    def sample_actions(self, device, observation, *, noise, **kwargs):
        return noise


def write_table(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def recording(root, idx, split, *, success=False, assisted=False):
    trial = f"trial_{idx}"
    path = root / trial
    path.mkdir(parents=True)
    n = 112 if assisted else 65
    times = np.arange(n) * 33_333_333 + 1_000_000_000
    meta = {
        "trial_id": trial,
        "split": split,
        "case_id": trial,
        "task_prompt": PROMPT,
        "model_id": "test",
        "model_sha256": "a" * 64,
        "coordinate_frame": "ur_base",
        "hz": 30,
        "start_ns": int(times[0]) - 1000,
        "action_units": ["m", "m", "m", "rad", "rad", "rad", "open_positive"],
    }
    outcome = {
        "autonomous_success": success,
        "assisted_success": assisted,
        "valid_for_comparison": True,
        "control_error": None,
        "reviewer": "test",
        "interventions": int(assisted),
        "terminal_reason": "done",
        "end_ns": int(times[-1]) + 1,
        "corrections_approved": assisted,
    }
    (path / "meta.json").write_text(json.dumps(meta))
    (path / "outcome.json").write_text(json.dumps(outcome))
    write_table(
        path / "telemetry.csv",
        ["trial_id", "timestamp_ns", *prepare.STATE],
        [[trial, t - 3, *([i / 200] * 7)] for i, t in enumerate(times)],
    )
    write_table(
        path / "applied.csv",
        ["trial_id", "timestamp_ns", "source", *prepare.ACTION],
        [[trial, t, "human" if assisted and i >= 55 else "model", *([idx / 10] * 7)] for i, t in enumerate(times)],
    )
    rows = []
    for cam in ("base", "wrist"):
        with av.open(str(path / f"{cam}.mp4"), mode="w") as video:
            stream = video.add_stream("mpeg4", rate=30)
            stream.width, stream.height = 64, 48
            for i, t in enumerate(times):
                rows.append([trial, cam, t - 2, t - 1, i])
                img = np.full((48, 64, 3), i + idx, np.uint8)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
            video.mux(stream.encode())
    write_table(path / "frames.csv", ["trial_id", "camera_id", "capture_ns", "receipt_ns", "video_index"], rows)


def dagger_fixture(parent):
    stats = normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7))
    norm = parent / "assets/yellow_v5/train/norm_stats.json"
    normalize.save(norm.parent, {"state": stats, "actions": stats})
    model = Probe()
    model.paligemma_with_expert.add_vlm_lora()
    safetensors.torch.save_model(model, parent / "model.safetensors")
    sources = {
        "config": "pi05_ur10e_yellow_v5_sim",
        "experiment": "v5_base",
        "start_step": 4610,
        "end_step": 5000,
        "parent_sha256": "a" * 64,
        "norm_sha256": sha256(norm),
        "corrections": [{"step": 4610, "accepted": 115, "model_sha256": "a" * 64}],
    }
    (parent / "sources.json").write_text(json.dumps(sources))
    return sources


def fixture(root):
    recordings = root / "recordings"
    recording(recordings, 1, "train", success=True)
    recording(recordings, 2, "train")
    recording(recordings, 3, "train", assisted=True)
    recording(recordings, 4, "val", success=True)
    recording(recordings, 5, "val")
    prepare.prepare(recordings, root / "real")
    value.train(root / "real", root / "labels", epochs=1)
    assert read_json(root / "labels/report.json")["limit"] == DEFAULT_VALUE_LIMIT
    parent = root / "parent"
    dagger_fixture(parent)
    v4, corr = root / "v4", root / "corrections"
    manifest = []
    for folder in [v4, corr]:
        (folder / "cache").mkdir(parents=True)
    for kind, split in itertools.product(("sim", "real"), ("train", "val", "test")):
        manifest.append({"kind": kind, "name": kind + "_" + split, "length": 72, "split": split})
    branch = {
        "name": "corr_mix4k_5000_D301",
        "kind": "sim",
        "split": "train",
        "case": "D301",
        "approved": True,
        "train_allowed": True,
        "source_policy": "mix4k_5000",
        "model_sha256": sha256(parent / "model.safetensors"),
        "length": 72,
    }
    (corr / "starts.csv").write_text(f"name,local_start\n{branch['name']},2\n{branch['name']},4\n")
    for rows, folder in ((manifest, v4), ([branch], corr)):
        (folder / "manifest.json").write_text(json.dumps(rows))
        for r in rows:
            file = folder / "cache" / r["name"]
            np.savez(
                file.with_suffix(".npz"),
                state=np.ones((72, 7), "f"),
                actions=np.full((72, 7), 0.5, "f"),
                weights=np.ones(72, "f"),
            )
            np.save(file.with_suffix(".npy"), np.full((72, 2, 168, 224, 3), 85, np.uint8))
    return {
        "YELLOW_ROOT": str(v4),
        "YELLOW_CACHE": str(v4 / "cache"),
        "RECAP_CORRECTIONS": str(corr),
        "RECAP_REAL": str(root / "real"),
        "RECAP_LABELS": str(root / "labels"),
    }


class TestPipeline(unittest.TestCase):
    def test_dagger_parent_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            sources = dagger_fixture(parent)
            norm = parent / "assets/yellow_v5/train/norm_stats.json"
            cfg = dataclasses.replace(
                get_config("pi05_ur10e_yellow_v5_recap"),
                pytorch_weight_path=str(parent),
                checkpoint_base_dir=str(root),
                exp_name="must-not-start",
            )
            self.assertEqual(policy.parent_stats(parent)[1], sources)
            with self.assertRaisesRegex(ValueError, "V5 DAgger"):
                train_pytorch.train_loop(dataclasses.replace(cfg, pytorch_weight_path=None))
            source_file = parent / "sources.json"
            for invalid in (
                {"config": "pi05_ur10e_yellow_v4_mix"},
                {"config": "pi05_ur10e_yellow_v5_base"},
                {"config": "pi05_ur10e_yellow_v5_recap"},
                {"config": "pi05_ur10e_yellow_v5_joint"},
                {"norm_sha256": "0" * 64},
                {"corrections": []},
                {"corrections": [{"step": 4610, "accepted": 115}], "parent_sha256": None},
                {"corrections": [{**sources["corrections"][0], "accepted": "115"}]},
                {"end_step": 4610},
                {"parent_sha256": "b" * 64},
            ):
                source_file.write_text(json.dumps({**sources, **invalid}))
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "V5 DAgger"):
                    policy.make_loader(cfg)
            source_file.write_text(json.dumps(sources))
            # A V4 normalization file, even with identical bytes, must never be used as fallback.
            norm.parents[1].rename(parent / "assets/yellow_v4_mix")
            with self.assertRaisesRegex(ValueError, "yellow_v5/train"):
                preflight.check_parent(parent)
            source_file.unlink()
            with self.assertRaisesRegex(ValueError, "V5 DAgger"):
                train_pytorch.train_loop(cfg)
            self.assertFalse(cfg.checkpoint_dir.exists())

    def test_timeout_end_labels(self):
        # Discard a timeout before the quantile calculation, even under a negative threshold.
        row = {"name": "late", "length": 900, "success": False, "terminal_reason": "timeout"}
        rows = [
            row,
            {**row, "name": "ok", "success": True, "terminal_reason": "success"},
            {**row, "name": "other", "terminal_reason": "early_stop"},
            {**row, "name": "history", "length": 50, "advantage_reference": False},
            {**row, "name": "reviewed"},
        ]
        windows = [
            {"name": name, "start": start, "advantage": a, "human": a is None}
            for name, start, a in (
                ("late", 849, -0.2),
                ("late", 850, 0.436172),
                ("ok", 850, 0.4),
                ("other", 850, -0.1),
                ("history", 0, -0.5),
                ("reviewed", 850, None),
            )
        ]
        kept, stats = value.label_windows(rows, windows, quantile=0.5)
        assert [(w["name"], w["start"]) for w in kept] == [
            ("late", 849),
            ("ok", 850),
            ("other", 850),
            ("reviewed", 850),
        ]
        assert [w["positive"] for w in kept] == [False, True, False, True]
        assert [w["advantage"] for w in kept] == [-0.2, 0.4, -0.1, None]
        assert stats["threshold"] == -0.1
        assert stats["timeout_windows_dropped"] == 2
        assert stats["reference_positive"] == stats["autonomous_positive"] == 1
        assert stats["reference_windows"] == stats["autonomous_windows"] == 3
        with self.assertRaisesRegex(ValueError, "no valid autonomous"):
            value.label_windows(rows, [windows[4]], quantile=0.6)
        with mock.patch.object(policy, "_load", return_value=(None, np.zeros(900, dtype=bool))):
            manifest = [{**row, "kind": "rollout", "split": "train"}]
            for positive in (True, False):
                stale = {"late": {850: {"human": False, "positive": positive}}}
                with self.assertRaisesRegex(ValueError, "excluded autonomous timeout"):
                    policy.ExtraPool(None, manifest, stale, correction=False)
            valid = {"late": {849: {"human": False, "positive": False}}}
            assert policy.ExtraPool(None, manifest, valid, correction=False).count == 1

    def test_value_budget(self):
        assert DEFAULT_VALUE_LIMIT == 1800
        failure = {"success": False, "assisted": False}
        human = np.zeros(DEFAULT_VALUE_LIMIT, dtype=bool)
        assert np.isfinite(value.returns(failure, human, DEFAULT_VALUE_LIMIT)).all()
        with self.assertRaisesRegex(ValueError, "outside common time budget"):
            value.returns(failure, np.zeros(DEFAULT_VALUE_LIMIT + 1, dtype=bool), DEFAULT_VALUE_LIMIT)
        with self.assertRaisesRegex(ValueError, "outside common time budget"):
            value.returns(failure, human, 900)

    def test_returns_and_interventions(self):
        human = np.zeros(180, bool)
        human[60:120] = True
        row = {"success": False, "assisted": True, "corrections_approved": True}
        ret = value.returns(row, human, 900)
        assert ret[59] == -0.5
        assert np.isnan(ret[75])
        assert ret[-1] == 0
        labels = dict(value.advantages(row, human, np.zeros(len(human)), 900))
        assert len(labels) == 33
        self.assertAlmostEqual(labels[10], -(900 + 49) / 1800, places=6)
        self.assertAlmostEqual(labels[0], -50 / 1800)
        assert labels[60] is None
        assert 11 not in labels
        assert 119 not in labels
        row["corrections_approved"] = False
        assert len(value.advantages(row, human, np.zeros(len(human)), 900)) == 22

    def test_value_scale_and_bins(self):
        human = np.zeros(900, bool)
        assert value.BINS == 201
        assert value.POST_QUANTILE == 0.6
        assert value.reward_scale(900) == 1800
        for success in (False, True):
            row = {"success": success, "assisted": False}
            ret = value.returns(row, human, 900)
            reward = np.full(900, -1.0)
            reward[-1] = 0 if success else -900
            np.testing.assert_allclose(ret, np.cumsum(reward[::-1])[::-1] / 1800, atol=1e-7)
            assert (np.diff(ret) > 0).all()
            # With an exact prediction all 851 windows, including the last, have zero TD error.
            np.testing.assert_allclose([a for _, a in value.advantages(row, human, ret, 900)], 0, atol=1e-7)
            bins = value.bin_indices(ret)
            assert len(set(bins)) == 101
            assert bins[-1] == (200 if success else 100)
            assert bins[0] == (100 if success else 0)
            np.testing.assert_allclose(np.linspace(-1, 0, 201)[bins], ret, atol=0.002501)
        for bad in (-1.001, 0.001, float("nan")):
            with self.assertRaisesRegex(ValueError, "invalid normalized"):
                value.bin_indices(np.array([bad]))

    def test_recording_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "reviewed"
            recording(folder, 1, "train", success=True)
            recording(folder, 2, "train", assisted=True)
            recording(folder, 3, "val")
            recording(folder, 4, "val", success=True)
            (root / "pending" / "unreviewed").mkdir(parents=True)
            path = folder / "trial_2" / "meta.json"
            path.write_text(json.dumps({**read_json(path), "case_id": "trial_1", "model_sha256": "b" * 64}))
            report = audit.audit(root)
            assert not report["blockers"], report
            assert report["pairs"][0]["outcomes"]["a_only"] == ["trial_1"]
            assert report["pairs"][0]["takeovers"] == [0, 1]
            assert report["pairs"][0]["n"] == 1
            assert report["coverage"]["train"]["approved_windows"] == 8
            assert report["coverage"]["train"]["autonomous_windows"] == 22
            assert report["pending"] == ["unreviewed"]
            assert report["limit"] == DEFAULT_VALUE_LIMIT
            assert report == audit.audit(folder)

            # Change acquisition time only. Both videos still exist and decode, but the wrist view is stale.
            frames = folder / "trial_3" / "frames.csv"
            rows = prepare.table(frames, "trial_3")
            for row in rows:
                if row["camera_id"] == "wrist":
                    row["capture_ns"] = int(row["capture_ns"]) - 90_000_000
            write_table(frames, rows[0].keys(), [row.values() for row in rows])
            path = folder / "trial_4" / "meta.json"
            path.write_text(json.dumps({**read_json(path), "case_id": " TRIAL_1 "}))
            report = audit.audit(root)
            assert "wrist: stale capture" in report["rejected"]["trial_3"]
            assert len(report["reviewed"]) == 3
            assert any("摆位冲突" in message for message in report["blockers"])
            assert not (folder / "cache").exists()

    def test_incremental_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, reviewed = root / "pending", root / "reviewed"
            recording(reviewed, 1, "train", success=True)
            recording(pending, 2, "val", assisted=True)
            unlabeled = pending / "trial_2" / "outcome.json"
            outcome = read_json(unlabeled)
            unlabeled.write_text(
                json.dumps(
                    {
                        **outcome,
                        "assisted_success": None,
                        "autonomous_success": None,
                        "reviewer": None,
                        "valid_for_comparison": False,
                        "corrections_approved": False,
                    }
                )
            )
            first = audit.incremental(root)
            assert first["limit"] == DEFAULT_VALUE_LIMIT
            assert len(first["reviewed"]) == 1
            assert first["pending_ok"][0]["human_steps"] == 57
            assert not read_json(unlabeled)["valid_for_comparison"]
            assert first["coverage"]["val"]["episodes"] == 0
            with mock.patch.object(prepare, "check_signals", side_effect=AssertionError("unexpected decode")):
                assert len(audit.incremental(root)["reused"]) == 2
            unlabeled.write_text(json.dumps(outcome))
            unlabeled.parent.rename(reviewed / "trial_2")
            next_report = audit.incremental(root)
            assert next_report["reused"] == ["reviewed/trial_1"]
            assert next_report["coverage"]["val"]["episodes"] == 1
            assert not next_report["pending"]
            assert len(audit.incremental(root, max_lag_ms=70)["reused"]) == 0
            video = reviewed / "trial_1" / "wrist.mp4"
            video.write_bytes(b"broken")
            assert "trial_1" in audit.incremental(root)["rejected"]
            assert "trial_1" in audit.incremental(root)["rejected"]
            assert not audit.audit(root)["reused"]

    def test_ambiguous_pairs(self):
        row = {
            "case": "S01",
            "split": "train",
            "protocol": {"timeout_s": 30},
            "success": True,
            "model_sha256": "a",
            "trace": "x",
            "interventions": 0,
        }
        other = {**row, "model_sha256": "b", "trace": "y"}
        for pair in (
            [row, row, other],
            [row, {**other, "protocol": {"timeout_s": 20}}],
            [row, {**other, "trace": "x"}],
        ):
            comparison = audit.paired(pair)[0]
            assert not comparison["n"]
            assert "S01" in comparison["excluded"]

    def test_guards(self):
        with self.assertRaisesRegex(ValueError, "past"):
            prepare.align(np.array([2, 3]), np.array([1]), 80)
        with self.assertRaisesRegex(ValueError, "stale"):
            prepare.align(np.array([2]), np.array([90_000_000]), 80)
        with self.assertRaisesRegex(ValueError, "leak"):
            prepare.check_split([{"split": s, "case": "same", "applied_sha256": s} for s in ("train", "val")])
        tf = AdvantagePrompt(PROMPT)
        assert tf({})["prompt"] == PROMPT + " Advantage: positive"
        assert tf({"advantage": -1})["prompt"] == PROMPT + " Advantage: negative"
        assert tf({"advantage": 0})["prompt"] == PROMPT

    def test_mask(self):
        actions = torch.arange(1, 5, dtype=torch.float32)[:, None, None].expand(4, 50, 7).clone()
        weights = torch.ones(4, 50)
        weights[:, 7] = 0
        actions[:, :5] = 1e4
        actions[:, 7] = 1e4
        model = Probe()
        fractions = policy.RECIPES["joint"][1]
        loss, means, _ = policy.weighted_rtc(model, None, actions, weights, torch.arange(4), fractions)
        torch.testing.assert_close(means, torch.tensor([1, 4, 9, 16]) * 0.49)
        loss.backward()
        self.assertAlmostEqual(model.scale.grad.item(), 1.4 * (0.3 + 0.8 + 0.9 + 6.4), places=4)

    def test_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(os.environ, fixture(root)):
                self.check_pipeline(root)

    def check_pipeline(self, root):
        labels = [json.loads(x) for x in (root / "labels/windows.jsonl").read_text().splitlines()]
        assert {x["name"] for x in labels} == {"trial_1", "trial_2", "trial_3"}
        assert sum(x["human"] for x in labels) == 8
        assert all(x["positive"] for x in labels if x["human"])
        with self.assertRaisesRegex(ValueError, "parent"):
            policy.corrections(root / "corrections", "wrong")
        branch_meta = root / "corrections/manifest.json"
        original = branch_meta.read_text()
        parent_hash = sha256(root / "parent/model.safetensors")
        for invalid in ({"case": "H001"}, {"approved": False}, {"train_allowed": False}, {"split": "val"}):
            branch_meta.write_text(json.dumps([{**json.loads(original)[0], **invalid}]))
            with self.assertRaises(ValueError):
                policy.corrections(root / "corrections", parent_hash)
        branch_meta.write_text(original)
        for variant, (counts, _) in policy.RECIPES.items():
            cfg = dataclasses.replace(
                get_config("pi05_ur10e_yellow_v5_" + variant),
                pytorch_weight_path=str(root / "parent"),
                num_workers=0,
                num_train_steps=1,
                checkpoint_base_dir=str(root),
                exp_name="unit",
            )
            batches, dc, provenance = policy.make_loader(cfg)
            assert provenance["parent_step"] == 5000
            assert provenance["parent_config"] == "pi05_ur10e_yellow_v5_sim"
            assert provenance["parent_sha256"] == parent_hash
            assert provenance["parent_sources_sha256"] == sha256(root / "parent/sources.json")
            assert provenance["norm_sha256"] == sha256(root / "parent/assets/yellow_v5/train/norm_stats.json")
            obs, actions, _, sources, indicator = next(batches)
            assert tuple(actions.shape) == (32, 50, 32)
            assert torch.isfinite(obs.state).all()
            assert torch.bincount(sources, minlength=4).tolist() == list(counts)
            assert (indicator[sources != 3] == 0).all()
            assert dc.asset_id == "yellow_v5/train"
            if counts[3]:
                assert (indicator != 0).any()
                tokenizer = dc.model_transforms.inputs[-2].tokenizer
                for i in range(32):
                    text = AdvantagePrompt(PROMPT)({"advantage": int(indicator[i])})["prompt"]
                    # Discretization uses the original unpadded 7D state.
                    expected, _ = tokenizer.tokenize(text, obs.state[i, :7].numpy())
                    np.testing.assert_array_equal(expected, obs.tokenized_prompt[i].numpy())
            assert cfg.model.rtc_training_max_delay == 15
        preflight.check_batch(cfg)
        with mock.patch.object(train_pytorch.openpi.models_pytorch.pi0_pytorch, "PI0Pytorch", Probe):
            train_pytorch.train_loop(cfg)
            assert (cfg.checkpoint_dir / "1/assets/yellow_v5/train/norm_stats.json").is_file()
            assert read_json(cfg.checkpoint_dir / "1/sources.json")["config"] == cfg.name
            assert (cfg.checkpoint_dir / "test_1.json").is_file()
            train_pytorch.train_loop(dataclasses.replace(cfg, num_train_steps=2, resume=True))
            assert (cfg.checkpoint_dir / "2/optimizer.pt").is_file()
        with (root / "real/cache/trial_1.npz").open("ab") as file:
            file.write(b"stale")
        with self.assertRaisesRegex(ValueError, "rollout changed"):
            policy.rollouts(root / "real", root / "labels")
        with (root / "labels/windows.jsonl").open("a") as file:
            file.write("\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            policy.rollouts(root / "real", root / "labels")


if __name__ == "__main__":
    unittest.main()
