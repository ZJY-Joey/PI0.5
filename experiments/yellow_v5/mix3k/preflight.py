"""CPU preflight against the verified parent and the actual production sampler."""

from collections import Counter
import csv
import dataclasses
import itertools
import os
from pathlib import Path
from types import SimpleNamespace

import cadence
import cases
import controller
import correction_windows as cw
from recovery_pool import ScenePool
import scenes
import shared
import torch
import train

from openpi.training import config
from openpi.training import yellow_v3 as yellow
from openpi.training.recap import policy

root = shared.RUN
assert root == Path(os.environ["YELLOW_V5_RUN"]) and not os.environ["CUDA_VISIBLE_DEVICES"]
assert all(
    Path(mod.__file__).is_relative_to(root)
    for mod in [cadence, train, controller, shared, cw, cases, scenes, config, policy, yellow]
)
m = shared.read(root / "m3.json")
assert Path(m["source"]) == shared.M3 == shared.checkpoint(3000)
assert shared.model_hash(3000) == m["sha256"]["model.safetensors"]
assert shared.checkpoint(3500).is_relative_to(root / "checkpoints") and not shared.checkpoint(3500).exists()
last = shared.read(root / "provenance/final_config.json")
assert shared.digest(yellow.paths()[0] / "manifest.json") == last["v4_manifest_sha256"]
assert shared.digest(policy.parent_stats(shared.M3)[1]) == last["norm_sha256"]
assert cadence.STEPS == tuple(range(3000, 8001, 500)) and cw.SPLIT_FROM == 3500 and cw.LR_FLOOR == 1e-5
with (root / "starts/splits.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
scenes.validate(rows)
for x in shared.read(root / "provenance/reference_v.json")["episodes"]:
    _, _, sha, noise = cases.loadcase("V", int(x["case"][1:]))
    assert sha == x["scene_sha256"] and noise == x["seed"]
assert all(cases.loadcase("D", i)[0].name == f"D{i:03d}.npz" for i in range(2001, 2141))
print("Seed, scenes, val, demo manifest and norm match")
for start in cadence.STARTS:
    cfg = train.cfg_for(start)
    assert (
        cfg.num_train_steps == start + 500 and cfg.max_train_steps == 8000 and cfg.pytorch_save_steps == (start + 500,)
    )
    assert cfg.batch_size == 32 and cfg.seed == 42 and cfg.checkpoint_dir == shared.CKPTS
    assert dataclasses.asdict(cfg.lr_schedule) == last["lr"] and cfg.pytorch_vlm_lora.peak_lr == 1e-5
    assert policy.recipe(cfg) == ((23, 6, 3, 0), (0.70, 0.20, 0.10, 0.0))
    assert cfg.pytorch_weight_path == str(shared.checkpoint(start))
print("10 segments, final schedule, batch 32, checkpoints and data quotas verified")


# Rebuild exact draws of the two transitions using a small known set of scene/branch ids.
class Old:
    nsim = 266959

    def __len__(self):
        return self.nsim + 23772


pool = ScenePool()
for j, start in enumerate(cadence.STARTS[:3]):
    for i in range(100):
        pool.families.append([len(pool.choices)])
        pool.choices.append([(f, 0) for f in range(20)])
        pool.start_phases.append(["descend"] * 20)
    pool.scene_counts[start] = len(pool.families)
    raw = SimpleNamespace(old=Old(), extra={1: pool})
    ranks = [iter(train.Order(raw, 42, r, 4, start)) for r in range(4)]
    for b in range(8):
        keys = [key for group in zip(*[itertools.islice(g, 8) for g in ranks]) for key in group]
        assert Counter(x[0] for x in keys) == {0: 23, 1: 6, 2: 3}
        old = sum(x[1] < j * 100 for x in keys if x[0] == 1)
        assert old == (3 if j else 0)
    print("start", start, "original 23, history", old, "latest", 6 - old, "real 3")
meta = torch.load(shared.M3 / "metadata.pt", weights_only=False, map_location="cpu")
target = torch.load(
    Path(os.environ["YELLOW_V5_MIX4K_RUN"]) / "checkpoints/pi05_ur10e_yellow_v5_sim/v5_base/8000/metadata.pt",
    weights_only=False,
    map_location="cpu",
)
for key in ["pytorch_vlm_lora", "lr_schedule", "batch_size", "seed", "optimizer", "model"]:
    assert dataclasses.asdict(train.cfg_for(3000))[key] == target["config"][key], key
state = torch.load(shared.M3 / "optimizer.pt", map_location="cpu", weights_only=False, mmap=True)
optimizer = torch.optim.AdamW(
    [
        {
            "params": [
                torch.nn.Parameter(state["state"].get(i, {}).get("exp_avg", torch.empty(0))) for i in group["params"]
            ]
        }
        for group in state["param_groups"]
    ]
)
stage = object.__new__(train.Round)
stage.step = 3000
stage.parent = shared.M3
assert stage.restore_optimizer(optimizer, 0, "cpu") == 3000 and len(optimizer.state) == 670
print("Verified parent 3000 and metadata for final recipe")
print("PREFLIGHT PASSED")
