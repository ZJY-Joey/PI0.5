"""CPU-only sampler replay, AdamW restoration and per-cohort loss audit for the 6500 switch."""

from collections import Counter
import importlib.util
from itertools import islice
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from cadence import STEPS
from cadence import before
import correction_windows as windows
from recovery_pool import ScenePool
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import write
import torch
from train import Order
from train import Round
from train import cfg_for
from train import merged_pool
from train import policy
from train import yellow_v3


def check_lr_and_moments():
    step = windows.SPLIT_FROM
    parent = checkpoint(step)
    config = cfg_for(before(step))
    require(config.lr_schedule.decay_lr == 2.5e-6, "original LR schedule changed")
    for start in (6500, 7000, 7500):
        cfg = cfg_for(start)
        require(
            cfg.lr_schedule.peak_lr == cfg.lr_schedule.decay_lr == cfg.pytorch_vlm_lora.peak_lr == 1e-5
            and cfg.num_train_steps == start + 500
            and cfg.pytorch_save_steps == (start + 500,),
            "LR or cadence drift",
        )
    state = torch.load(parent / "optimizer.pt", map_location="cpu", weights_only=False, mmap=True)
    groups = []
    for group in state["param_groups"]:
        tensors = [
            torch.nn.Parameter(
                torch.empty_like(state["state"][i]["exp_avg"]) if i in state["state"] else torch.empty(1)
            )
            for i in group["params"]
        ]
        groups.append({"params": tensors})
    optim = torch.optim.AdamW(groups, lr=windows.LR_FLOOR)
    cursor = Round.restore_optimizer(SimpleNamespace(parent=parent, step=step), optim, 0, "cpu")
    require(cursor == step and len(optim.state) == 670, "optimizer was not restored")
    require(all(int(v["step"]) == step for v in optim.state.values()), "missing moments")
    return {
        "parent": step,
        "parent_lr": optim.param_groups[0]["lr"],
        "states": len(optim.state),
        "new_lr": windows.LR_FLOOR,
    }


def check_weights():
    # A constant loss per window makes its coefficient in the actual RTC reduction directly observable.
    costs = torch.arange(1.0, 33.0, requires_grad=True)

    class Costs:
        def sample_rtc_delay(self, n, device):
            return torch.arange(n, device=device) % 11

        def __call__(self, *args, **kwargs):
            return costs[:, None, None].expand(32, 50, 7)

    _, fractions = policy.recipe(cfg_for(6500))
    source = torch.tensor([0] * 23 + [1] * 6 + [2] * 3)
    loss, _, _ = policy.weighted_rtc(Costs(), None, torch.zeros(32, 50, 7), torch.ones(32, 50), source, fractions)
    weights = torch.autograd.grad(loss, costs)[0].split([23, 3, 3, 3])
    shares = torch.stack([w.sum() for w in weights])
    torch.testing.assert_close(shares, torch.tensor([0.70, 0.10, 0.10, 0.10]))
    return [round(float(v), 5) for v in shares]


def check_rotation():
    # Only sampler indices are generated here. No synthetic example is added to a training directory.
    pool = ScenePool()
    for step in STEPS[:-1]:
        for _ in range(2):
            pool.families.append([len(pool.choices)])
            pool.choices.append([(i, 0) for i in range(24)])
            pool.start_phases.append(["descend"] * 24)
        pool.scene_counts[step] = len(pool.families)
    continuous = windows.batches(pool, 42, 6500)
    for step in (6500, 7000, 7500):
        lo, hi = pool.scene_counts[before(step)], pool.scene_counts[step]
        expected = list(islice(continuous, 500))
        require(expected == list(islice(windows.batches(pool, 42, step), 500)), "rotation cursor drift")
        for row in expected:
            require(all(e < lo for e, *_ in row[:3]) and all(lo <= e < hi for e, *_ in row[3:]), "wrong cohort")


def audit(step):
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "" and step in (6000, 6500, 7000, 7500), "CPU audit only")
    result = {"pool_step": step, "optimizer_updates": 0, "counterfactual": step < windows.SPLIT_FROM}
    result["optimizer"] = check_lr_and_moments()
    result["loss_coefficients"] = check_weights()
    check_rotation()
    result["rotations"] = [6500, 7000, 7500]
    print("Validated optimizer, loss weights and pool rotation", flush=True)
    root = ROOT / str(step)
    chain = read(root / "chain.json")
    pool = merged_pool(step, chain)
    source = RUN / "recipe_6500/original/loop/correction_windows.py"
    spec = importlib.util.spec_from_file_location("prior_windows", source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    require(legacy.specification() == windows.specification(), "within-branch sampling changed")
    seed = cfg_for(step).seed
    base = list(islice(legacy.batches(pool, seed, 4000), step + 500 - 4000))
    stop = min(step, windows.SPLIT_FROM) - 4000
    require(base[:stop] == list(islice(windows.batches(pool, seed, 4000), stop)), "previous samples changed")
    result["old_steps_checked"] = stop
    cutoff = pool.scene_counts[before(step)]
    boundary = pool.families[cutoff][0]
    require(len(pool.families) - cutoff == chain[-1]["accepted"], "wrong pool boundary")

    def exposure(batches):
        counts = Counter(ep for batch in batches for ep, _, _ in batch)
        groups = {}
        for label, family in (("history", pool.families[:cutoff]), ("latest", pool.families[cutoff:])):
            freq = [sum(counts[e] for e in f) for f in family]
            groups[label] = {
                "draws": sum(freq),
                "scenes": len(freq),
                "scenes_hit": sum(v > 0 for v in freq),
                "branches": sum(map(len, family)),
                "branches_hit": sum(counts[e] > 0 for f in family for e in f),
                "per_scene": round(sum(freq) / len(freq), 3),
            }
        return groups

    result["prior_sampler"] = exposure(base[-500:])
    # Use the actual 6000 pool for a counterfactual before the 6500 collection has finished.
    with patch.object(windows, "SPLIT_FROM", min(windows.SPLIT_FROM, step)):
        batches = list(islice(windows.batches(pool, seed, step), 500))
        raw = policy.Windows(yellow_v3.Episodes("train", ["sim", "real"]), {1: pool})
        ranks = [iter(Order(raw, seed, rank, 4, step)) for rank in range(4)]
        for row in batches:
            batch = [x for chunk in zip(*(islice(it, 8) for it in ranks), strict=True) for x in chunk]
            require([x[0] for x in batch] == [0] * 23 + [1] * 6 + [2] * 3, "batch layout")
            require([x[1:] for x in batch[23:29]] == row, "distributed sampler drift")
            require(all(e < boundary for e, *_ in row[:3]) and all(e >= boundary for e, *_ in row[3:]), "split")
        result["split_sampler"] = exposure(batches)
        require(all(v["draws"] == 1500 for v in result["split_sampler"].values()), "cohort mass")
    result["batches_checked"] = len(batches)
    result["ranks"] = len(ranks)
    return result


if __name__ == "__main__":
    record = audit(int(sys.argv[1]))
    path = Path(sys.argv[2])
    require(path.resolve().parent == RUN / "recipe_6500", "only write isolated audit output")
    write(path, record)
    print(record)
