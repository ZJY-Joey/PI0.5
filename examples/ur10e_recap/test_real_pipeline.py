"""Synthetic real-recording contract and regression tests. No device or user recordings needed."""

# ruff: noqa: PT009, PT027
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

from openpi.models_pytorch import gemma_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.policy_config import create_trained_policy
from openpi.policies.ur10e_vegetable_policy import AdvantagePrompt
from openpi.shared import normalize
from openpi.training.config import get_config
from openpi.training.recap import PROMPT
from openpi.training.recap import read_json
from openpi.training.recap import real as recap
from openpi.training.recap import sha256
from openpi.training.recap.real import corrections
from openpi.training.recap.real import label
from openpi.training.recap.real import policy
from openpi.training.recap.real import preflight
from openpi.training.recap.real import prepare
from openpi.training.recap.real import review
from openpi.training.recap.real import siglip_value
from openpi.training.recap.real import value
from openpi.training.recap.real import vision
from scripts import train_pytorch

PARENT = "pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base"
DENSE = "pi05_ur10e_yellow_block_slot1_rtc_52_12_12_action_expert"


def write_table(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def recording(
    root, idx, split, *, success=False, assisted=False, model="a" * 64, norm="b" * 64, config=PARENT, session="day1"
):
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
        "model_id": config,
        "training_config": config,
        "data_origin": "real",
        "train_allowed": True,
        "test_session_id": session,
        "session_name": "same",
        "norm_stats_sha256": norm,
        "horizon": 50,
        "timeout_s": 30.0,
        "rtc_version": "v2",
        "model_sha256": model,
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


_PALI = gemma_pytorch.PaliGemmaForConditionalGeneration


def compact(config):
    cfg = config
    # The default HF vision widths are hardcoded for Gemma 2B in the production wrapper.
    vision = cfg.vision_config
    vision.hidden_size = vision.projection_dim = cfg.text_config.hidden_size
    vision.num_hidden_layers = 1
    vision.intermediate_size = 128
    vision.num_attention_heads = 4
    vision.patch_size = 32
    cfg.projection_dim = cfg.text_config.hidden_size
    return _PALI(cfg)


def fixture(root, **metadata):
    rec = root / "recordings" / "reviewed"
    recording(rec, 1, "train", success=True, **metadata)
    recording(rec, 2, "train", **metadata)
    recording(rec, 3, "train", assisted=True, **metadata)
    recording(rec, 4, "val", success=True, **metadata)
    recording(rec, 5, "val", **metadata)
    prepare.prepare(rec.parent, root / "real")
    value.train(root / "real", root / "fitted", epochs=1, batch=16)
    label.label(root / "real", root / "fitted", root / "labels")
    return {"RECAP_REAL": str(root / "real"), "RECAP_LABELS": str(root / "labels"), "RECAP_DEMOS": ""}


class TestContract(unittest.TestCase):
    def test_value_and_window_math(self):
        r = {
            "length": 65,
            "success": False,
            "assisted": False,
            "corrections_approved": False,
            "terminal_reason": "completed",
            "limit": 65,
            "name": "trial",
            "review": {"protective_stop": False, "failure_at": None, "takeovers": []},
        }
        h = np.zeros(65, bool)
        v = np.linspace(-0.9, -0.2, 65)
        g = value.returns(r, h, 65)
        self.assertAlmostEqual(g[0], -129 / 130)
        self.assertAlmostEqual(g[-1], -0.5)
        a = value.advantages(r, h, v, 65)
        self.assertEqual(len(a), 16)
        self.assertAlmostEqual(a[0][1], v[50] - v[0] - 50 / 130)
        self.assertAlmostEqual(a[-1][1], g[15] - v[15])
        w = [{"name": "trial", "start": t, "advantage": x, "human": False} for t, x in a]
        kept, report = value.label_windows([r], w, quantile=0.6)
        self.assertEqual([k["start"] for k in kept], list(range(15)))
        self.assertEqual(report["threshold"], np.quantile([x for _, x in a[:-1]], 0.6))
        r["success"] = True
        self.assertFalse(recap.timeout_end(r, 15))
        self.assertEqual(value.returns(r, h, 65)[-1], 0)

    def test_assisted_success_never_rewards_model(self):
        h = np.arange(112) >= 55
        row = {"assisted": True, "success": False, "corrections_approved": False}
        g = value.returns(row, h, 900)
        self.assertEqual(g[54], -0.5)
        self.assertAlmostEqual(g[55], -56 / 1800)
        self.assertEqual(g[-1], 0)
        self.assertTrue(np.isnan(value.returns({**row, "assisted": False}, h, 900)[55:]).all())
        scores = value.advantages(row, h, np.zeros(112), 900)
        self.assertEqual([t for t, _ in scores], list(range(6)))
        row["corrections_approved"] = True
        self.assertEqual(value.advantages(row, h, np.zeros(112), 900)[6:], [(i, None) for i in range(55, 63)])

    def test_review_overrides_even_a_positive_terminal_advantage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "problem"
            p.mkdir()
            timeline = np.arange(294)
            outcome = {"terminal_reason": "stopped", "first_failure_code": "保护性停止"}
            signals = review.review_signals(p, outcome, timeline, np.zeros(294, bool))
            row = dict(name=p.name, length=294, success=False, limit=1800, review=signals, **outcome)
            self.assertTrue(signals["protective_stop"])
            clean = {**row, "name": "ok", "success": True, "review": {**signals, "protective_stop": False}}
            windows = [
                {"name": "ok", "start": 0, "advantage": -0.2, "human": False},
                {"name": "ok", "start": 1, "advantage": 0.2, "human": False},
                {"name": p.name, "start": 244, "advantage": 0.0008075833320617676, "human": False},
            ]
            kept, info = value.label_windows([row, clean], windows, quantile=0.5)
            self.assertEqual([w["name"] for w in kept], ["ok", "ok"])
            self.assertEqual(info["threshold"], 0)
            self.assertEqual(info["excluded_windows"], {"protective_stop": 1})
            (p / "events.jsonl").write_text(
                json.dumps({"trial_id": p.name, "event_type": "failure_mark", "timestamp_ns": 120})
            )
            row["review"] = review.review_signals(p, {}, timeline, np.zeros(294, bool))
            self.assertIsNone(review.exclusion(row, 70, manual=False))
            self.assertEqual(review.exclusion(row, 71, manual=False), "failure_mark")
            self.assertEqual(review.exclusion(row, 120, manual=False), "failure_mark")
            self.assertEqual(review.exclusion(row, 244, manual=False), "failure_end")
            self.assertIsNone(
                review.exclusion({**row, "corrections_approved": True}, 130, manual=True, manual_drops={})
            )
            self.assertEqual(review.exclusion({**row, "corrections_approved": False}, 130, manual=True), "not_approved")

    def test_siglip_held_out_scoring_and_independent_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = root / "recordings" / "reviewed"
            for i in range(1, 7):
                recording(rec, i, "train" if i < 5 else "val", success=i in (1, 5), assisted=i in (3, 4, 6))
            outcome = rec / "trial_4/outcome.json"
            outcome.write_text(json.dumps({**read_json(outcome), "corrections_approved": False}))
            prepare.prepare(rec.parent, root / "real")
            rows = read_json(root / "real/manifest.json")
            rng = np.random.default_rng(35)
            for r in rows:
                folder = root / "features" / r["name"]
                folder.mkdir(parents=True)
                x = rng.standard_normal((r["length"], *vision.FEATURE_SHAPE)).astype("f2")
                np.save(folder / "features.npy", x)
                (folder / "source.json").write_text(
                    json.dumps(
                        {
                            "encoder": vision.FEATURE_ID,
                            "backbone_sha256": "c" * 64,
                            "images_sha256": r["images_sha256"],
                            "features_sha256": sha256(folder / "features.npy"),
                        }
                    )
                )
            siglip_value.train(root / "real", root / "features", root / "fitted", epochs=1, folds=2, batch=64)
            fit = read_json(root / "fitted/fit.json")
            self.assertEqual(fit["train_unapproved_assisted_frames"], 57)
            self.assertEqual(fit["train_assisted_frames"], 114)
            self.assertEqual(fit["train_autonomous_frames"], 240)
            self.assertTrue(fit["separate_assisted_head"])
            label.label(root / "real", root / "fitted", root / "labels", features=root / "features")
            info = read_json(root / "labels/report.json")
            for d in info["episodes"]:
                fold = d["value_fold"]
                if d["split"] == "train":
                    self.assertIn(d["case"], info["folds"][fold]["excluded_groups"])
                else:
                    self.assertEqual(fold, -1)
            with (root / "labels/frames.csv").open() as f:
                tr = [r for r in csv.DictReader(f) if r["trial_id"] == "trial_4"]
            self.assertEqual(float(tr[54]["return"]), -0.5)
            self.assertEqual(float(tr[-1]["return"]), 0.0)
            self.assertTrue(all(r["return"] and not r["positive_train"] for r in tr[55:]))
            self.assertFalse(tr[5]["positive_train"])
            windows = [json.loads(line) for line in (root / "labels/windows.jsonl").read_text().splitlines()]
            self.assertEqual({w["name"] for w in windows if w["human"]}, {"trial_3"})
            pool, _ = policy.pools(root / "real", root / "labels", rows)
            self.assertEqual(pool.count, len(windows))
            # A regenerated hash must not allow an excluded action back through the policy loader.
            path = root / "labels/windows.jsonl"
            with path.open("a") as stream:
                stream.write(
                    json.dumps({"name": "trial_4", "start": 55, "human": True, "advantage": None, "positive": True})
                    + "\n"
                )
            info["windows_sha256"] = sha256(path)
            (root / "labels/report.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "not_approved"):
                policy.read_windows(root / "labels", root / "real", rows)
            (root / "fitted/fold-0.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "fold checkpoint"):
                label.label(root / "real", root / "fitted", root / "again", features=root / "features")

    def test_assisted_loss_does_not_train_autonomous_output(self):
        net = siglip_value.ValueHead(np.zeros(7), np.ones(7)).eval()
        features = torch.randn(2, *vision.FEATURE_SHAPE)
        states = torch.randn(2, 7)
        manual = torch.tensor([False, True])
        logits = net(features, states, manual)
        torch.testing.assert_close(logits[0], net(features, states)[0])
        logits[1, 2].backward()
        self.assertEqual(torch.count_nonzero(net.head[-1].weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(net.assisted_head.weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(net.project[1].weight.grad).item(), 0)

    def test_repeated_placement_cannot_cross_folds(self):
        rows = [
            {"case": case, "placement_group": group, "split": "train", "success": False}
            for case, group in (("24", "24"), ("j24", "24"), ("25", "25"))
        ]
        assignments = siglip_value.split_folds(rows, 2, 42)
        self.assertEqual(set(assignments), {"24", "25"})
        self.assertNotEqual(assignments["24"], assignments["25"])

    def test_motion_screening_preserves_alignment_grip_and_boundaries(self):
        t = np.arange(110, dtype=np.int64) * 35_000_000
        s = np.zeros((len(t), 7))
        screen = corrections._screen_segment  # noqa: SLF001
        waits = screen(s, s, t)
        self.assertEqual(set(waits), set(range(61)))
        self.assertEqual(set(waits.values()), {"manual_pause"})
        self.assertFalse(screen(s[:49], s[:49], t[:49]))
        grip = s.copy()
        grip[76:, 6] = 1.0
        retained = set(waits) - set(screen(s, grip, t))
        self.assertTrue(any(i <= 75 < 76 < i + 50 for i in retained))
        self.assertFalse(any(i + 49 < 76 for i in retained))
        # A slow, continuous insertion and an in-place rotation have real progress.
        insertion = s.copy()
        insertion[:, 2] = -np.arange(len(t)) * 0.0001
        self.assertFalse(screen(insertion, insertion, t))
        rotation = s.copy()
        rotation[:, 4] = np.arange(len(t)) * 0.004
        self.assertFalse(screen(rotation, rotation, t))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            screen(s, s, t[::-1])

    def test_out_and_back_vs_productive_alignment(self):
        t = np.arange(50, dtype=np.int64) * 35_000_000
        s = np.zeros((50, 7))
        s[:, 0] = 0.012 * np.sin(np.linspace(0, np.pi, len(s)))
        self.assertEqual(corrections._screen_segment(s, s, t), {0: "manual_reversal"})  # noqa: SLF001
        s[:, 2] = np.linspace(0, -0.009, len(s))
        self.assertFalse(corrections._screen_segment(s, s, t))  # noqa: SLF001
        # A short single correction is below the excursion floor.
        s[:, 2] = 0
        s[:, 0] *= 0.25
        self.assertFalse(corrections._screen_segment(s, s, t))  # noqa: SLF001

    def test_motion_screen_fails_closed_on_tampered_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            names = ["approved", "held", "unapproved"]
            path = root / "cache/approved.npz"
            human = np.r_[np.zeros(65, bool), np.ones(70, bool), np.zeros(50, bool), np.ones(49, bool)]
            state = np.zeros((len(human), 7))
            np.savez(path, state=state, actions=state, human=human, timestamp_ns=np.arange(len(human)) * 35_000_000)
            r = {
                "name": names[0],
                "length": len(human),
                "split": "train",
                "corrections_approved": True,
                "arrays_sha256": sha256(path),
                "limit": 1800,
                "review": {"protective_stop": False},
            }
            self.assertEqual(set(corrections.manual_exclusions(root, r)), set(range(65, 86)))
            self.assertFalse(corrections.manual_exclusions(root, {**r, "name": names[1], "split": "val"}))
            self.assertFalse(
                corrections.manual_exclusions(root, {**r, "name": names[2], "corrections_approved": False})
            )
            with self.assertRaisesRegex(ValueError, "missing manual segment"):
                review.exclusion(r, 65, manual=True)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([r]))
            windows = root / "windows.jsonl"
            windows.write_text(
                json.dumps({"name": r["name"], "start": 65, "human": True, "positive": True, "advantage": None}) + "\n"
            )
            info = {
                "schema": 1,
                "value_model": value.SIGLIP_ID,
                "target_rule": value.TARGET_RULE,
                "horizon": 50,
                "limit": 1800,
                "label_rule": review.LABEL_RULE,
                "manifest_sha256": sha256(manifest),
                "windows_sha256": sha256(windows),
                "autonomous_positive": 1,
                "autonomous_windows": 2,
            }
            (root / "report.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "manual_pause"):
                policy.read_windows(root, root, [r])

    def test_session_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = root / "recordings" / "reviewed"
            recording(rec, 1, "train")
            recording(rec, 2, "train", success=True)
            recording(rec, 3, "val", session="day2", model="c" * 64)
            (rec.parent / "pending" / "unreviewed").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "multiple weights"):
                prepare.prepare(rec.parent, root / "unused")
            out = root / "cache"
            prepare.prepare(rec, out, sessions=["day1"], val_cases=["TRIAL_2"])
            rows = read_json(out / "manifest.json")
            self.assertEqual([r["split"] for r in rows], ["train", "val"])
            self.assertEqual(rows[1]["recorded_split"], "train")
            self.assertEqual(rows[0]["test_session_id"], "day1")
            with self.assertRaisesRegex(ValueError, "leak"):
                prepare.check_split([rows[0], {**rows[1], "case": "TRIAL_1"}])
            with self.assertRaisesRegex(ValueError, "duplicate trace"):
                prepare.check_split([rows[0], {**rows[1], "trace_sha256": rows[0]["trace_sha256"]}])
            with self.assertRaisesRegex(ValueError, "mixed norm"):
                prepare.check_split([rows[0], {**rows[1], "norm_stats_sha256": "d" * 64}])
            with self.assertRaises(FileExistsError):
                prepare.prepare(rec, out, sessions=["day1"], val_cases=["trial_2"])

    def test_reject_sim_stale_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recording(root, 1, "train")
            trial = root / "trial_1"
            path = trial / "meta.json"
            meta = read_json(path)
            for changes in (
                {"data_origin": "mujoco"},
                {"train_allowed": False},
                {"training_config": "pi05_ur10e_yellow_v4_sim"},
            ):
                path.write_text(json.dumps({**meta, **changes}))
                with self.assertRaises(ValueError):
                    prepare.recording_info(trial)
            path.write_text(json.dumps(meta))
            p = trial / "outcome.json"
            p.write_text(json.dumps({**read_json(p), "control_error": "failure"}))
            with self.assertRaisesRegex(ValueError, "controller error"):
                prepare.convert(trial, root, 80)
            with self.assertRaisesRegex(ValueError, "stale"):
                prepare.align(np.array([1]), np.array([90_000_000]), 80)
            with self.assertRaisesRegex(ValueError, "past"):
                prepare.align(np.array([2]), np.array([1]), 80)

    def test_label_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            fit = read_json(root / "fitted/fit.json")
            self.assertEqual(fit["train_frames"], 242)
            info = read_json(root / "labels/report.json")
            self.assertEqual(info["manual_windows"], 8)
            self.assertEqual(info["autonomous_windows"], 36)
            self.assertEqual(info["excluded_windows"], {"takeover_end": 1, "failure_end": 1})
            windows = [json.loads(s) for s in (root / "labels/windows.jsonl").read_text().splitlines()]
            self.assertEqual({w["name"] for w in windows}, {"trial_1", "trial_2", "trial_3"})
            self.assertTrue(all(w["positive"] for w in windows if w["human"]))
            with (root / "labels/frames.csv").open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual(len(frames), 372)
            self.assertTrue(all(not r["positive_train"] for r in frames if r["split"] == "val"))
            self.assertTrue(all(r["return"] for r in frames if r["source"] == "human"))
            self.assertTrue(all(not r["positive_train"] for r in frames if r["excluded_window_reason"]))
            self.assertTrue(all(-1 <= float(r["value"]) <= 0 for r in frames))
            label.label(root / "real", root / "fitted", root / "again", quantile=0.5)
            self.assertEqual((root / "again/report.json").is_file(), True)
            rows = read_json(root / "real/manifest.json")
            train, val = policy.pools(root / "real", root / "labels", rows)
            self.assertEqual((train.count, val.count), (44, 16))
            raw = policy.Windows(train)
            full = list(itertools.islice(policy.Order(raw, 16, 42, 0, 0, 1), 32))
            for rank in (0, 1):
                self.assertEqual(list(itertools.islice(policy.Order(raw, 16, 42, 1, rank, 2), 8)), full[16 + rank :: 2])
            (root / "labels/windows.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                policy.pools(root / "real", root / "labels", rows)
            (root / "fitted/value.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                label.label(root / "real", root / "fitted", root / "bad")

    def test_real_demo_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "frames"
            frames.mkdir()
            rows = [
                {"name": "real_train_0000", "kind": "real", "split": "train", "length": 53},
                {"name": "real_val_0001", "kind": "real", "split": "val", "length": 52},
                {"name": "sim_train_0001", "kind": "sim", "split": "train", "length": 52},
            ]
            (root / "manifest.json").write_text(json.dumps(rows))
            np.savez(frames / "real_train_0000.npz", state=np.ones((53, 7), "f"), actions=np.ones((53, 7), "f"))
            np.save(frames / "real_train_0000.npy", np.ones((53, 2, 168, 224, 3), np.uint8))
            demos = policy.demos(root)
            self.assertEqual(demos.count, 4)
            raw = policy.Windows(demos, demos)
            items = list(itertools.islice(policy.Order(raw, 16, 42, 0, 0, 1), 16))
            self.assertEqual(sum(src for src, _, _, _ in items), 4)
            self.assertEqual(raw[items[0]]["actions"].shape, (50, 7))

    def test_prompt(self):
        tf = AdvantagePrompt(PROMPT)
        self.assertEqual(tf({})["prompt"], PROMPT + " Advantage: positive")
        self.assertEqual(tf({"advantage": 0})["prompt"], PROMPT)
        self.assertEqual(tf({"advantage": -1})["prompt"], PROMPT + " Advantage: negative")
        with self.assertRaises(ValueError):
            tf({"advantage": 0.5})
        with self.assertRaises(ValueError):
            tf({"prompt": PROMPT + " Advantage: negative"})
        self.assertFalse(get_config(PARENT).data.advantage_conditioned)

    def test_full76_parent_configs(self):
        for variant in ("action_expert", "vlm_lora", "vlm_lora_from_base"):
            name = f"pi05_ur10e_yellow_block_slot1_rtc_full76_{variant}"
            cfg = get_config(name)
            self.assertEqual(cfg.data.repo_id, "ur10e_yellow_block_slot_20261210_rtc_full76/train")
            self.assertEqual(cfg.model.rtc_training_max_delay, 15)
            self.assertEqual(cfg.pytorch_vlm_lora is not None, variant != "action_expert")
            self.assertFalse(cfg.data.advantage_conditioned)


class TestSmallPolicy(unittest.TestCase):
    def run_policy(self, root, *, dense):
        """Real OpenPI graph, reduced language and vision widths. No robot or production weights."""
        torch.manual_seed(42)
        parent = root / "parent"
        cfg = get_config(recap.CONFIG)
        cfg = dataclasses.replace(
            cfg,
            pytorch_weight_path=str(parent),
            checkpoint_base_dir=str(root / "out"),
            exp_name="probe",
            batch_size=4,
            num_train_steps=1,
            save_interval=1,
            ur10e_rtc_validation_interval=1,
            pytorch_training_precision="float32",
            model=dataclasses.replace(
                cfg.model, paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32"
            ),
        )
        name = DENSE if dense else PARENT
        asset = get_config(name).data.repo_id
        norm = normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7))
        normalize.save(parent / "assets" / asset, {"state": norm, "actions": norm})
        model = PI0Pytorch(cfg.model)
        if not dense:
            model.paligemma_with_expert.add_vlm_lora(16, 32, 0.05)
        safetensors.torch.save_model(model, parent / "model.safetensors")
        del model
        env = fixture(
            root,
            config=name,
            model=sha256(parent / "model.safetensors"),
            norm=sha256(parent / "assets" / asset / "norm_stats.json"),
        )
        with mock.patch.dict(os.environ, env):
            preflight.check(parent, batch_size=4)
            train_pytorch.train_loop(cfg)
            checkpoint = cfg.checkpoint_dir / "1"
            self.assertTrue((cfg.checkpoint_dir / "best" / "validation.json").exists())
            src = read_json(checkpoint / "sources.json")
            self.assertEqual(src["parent_has_lora"], not dense)
            self.assertEqual(src["norm_sha256"], sha256(checkpoint / "assets" / recap.ASSET / "norm_stats.json"))
            self.assertEqual(src["parent_sha256"], sha256(parent / "model.safetensors"))
            with safetensors.safe_open(checkpoint / "model.safetensors", framework="pt") as f:
                self.assertTrue(
                    any(f.get_tensor(k).abs().max().item() > 0 for k in list(f.keys()) if k.endswith(".up.weight"))
                )
            if dense:
                return
            train_pytorch.train_loop(dataclasses.replace(cfg, num_train_steps=2, resume=True))
            self.assertEqual(read_json(cfg.checkpoint_dir / "2/sources.json"), src)
            loaded = create_trained_policy(cfg, checkpoint, pytorch_device="cpu", rtc_mode="v2", rtc_denoise_steps=2)
            rgb = np.zeros((168, 224, 3), np.uint8)
            request = {"image": rgb, "wrist_image": rgb, "state": np.zeros(7, "f")}
            noise = np.zeros((50, 32), "f")
            pos = loaded.infer(request, noise=noise)["actions"]
            neg = loaded.infer({**request, "advantage": -1}, noise=noise)["actions"]
            self.assertEqual(pos.shape, (50, 7))
            self.assertTrue(np.isfinite(pos).all() and np.isfinite(neg).all())
            self.assertGreater(np.max(abs(pos - neg)), 0)
            prefixed = loaded.infer({**request, "prefix_actions": pos[:5].astype("f"), "prefix_delay": 5}, noise=noise)[
                "actions"
            ]
            np.testing.assert_allclose(prefixed[:5], pos[:5], atol=1e-4)
            with self.assertRaisesRegex(ValueError, "changed since"):
                train_pytorch.train_loop(dataclasses.replace(cfg, num_train_steps=3, seed=73, resume=True))

    def test_real_lora(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", compact),
        ):
            self.run_policy(Path(tmp), dense=False)

    def test_real_dense(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", compact),
        ):
            self.run_policy(Path(tmp), dense=True)


if __name__ == "__main__":
    unittest.main()
