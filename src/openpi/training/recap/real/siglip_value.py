"""Fit a distributional head on frozen OpenPI SigLIP features, with placement-disjoint scoring."""

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from openpi.training.recap import HORIZON
from openpi.training.recap import new_directory
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import value
from openpi.training.recap.real.prepare import case_key
from openpi.training.recap.real.vision import FEATURE_ID
from openpi.training.recap.real.vision import FEATURE_SHAPE


class ValueHead(nn.Module):
    """Share visual features, with an optional separate return distribution during teleoperation."""

    def __init__(self, mean, std, *, separate=True):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean).float())
        self.register_buffer("std", torch.as_tensor(std).float().clamp_min(1e-4))
        self.register_buffer("bins", torch.linspace(-1, 0, value.BINS))
        self.project = nn.Sequential(
            nn.LayerNorm(FEATURE_SHAPE[-1], elementwise_affine=False), nn.Linear(FEATURE_SHAPE[-1], 64), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(2 * 4 * 64 + 7, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, value.BINS)
        )
        # Same initial logits and RNG stream as the shared-head control.
        self.assisted_head = copy.deepcopy(self.head[-1]) if separate else None

    def forward(self, features, state, manual=None):
        rgb = self.project(features.float()).flatten(1)
        inputs = torch.cat([rgb, (state - self.mean) / self.std], dim=1)
        if self.assisted_head is None or manual is None:
            return self.head(inputs)
        hidden = self.head[:-1](inputs)
        return torch.where(manual[:, None], self.assisted_head(hidden), self.head[-1](hidden))

    def predict(self, features, state, manual=None):
        return self(features, state, manual).softmax(-1) @ self.bins


def group(row):
    return case_key(str(row.get("placement_group", row["case"])))


def split_folds(rows, folds, seed):
    """Hold out whole placements, including all repeats and both sides of a handoff."""
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            groups[group(row)].append(row)
    require(2 <= folds <= len(groups), "need at least one training placement per fold")
    rng = np.random.default_rng(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    keys.sort(key=lambda k: not any(r["success"] for r in groups[k]))
    return {key: i % folds for i, key in enumerate(keys)}


def train(
    root,
    features,
    output,
    *,
    device="cpu",
    epochs=8,
    batch=128,
    seed=42,
    folds=5,
    compare_approved=False,
    shared_head=False,
):
    require(batch > 0 and epochs > 0, "invalid training arguments")
    rows, limit, data = value.open_data(root, features)
    assignments = split_folds(rows, folds, seed)
    indices = [assignments[group(r)] if r["split"] == "train" else -1 for r in rows]
    # Only frozen features are shared. State normalization is fit anew inside every fold.
    features_all = torch.as_tensor(np.concatenate(data.images), device=device)
    states = torch.as_tensor(np.concatenate(data.states), device=device)
    targets = torch.as_tensor(np.concatenate(data.classes), device=device)
    offsets = np.cumsum([0] + [r["length"] for r in rows])
    fold_id = torch.as_tensor(np.repeat(indices, np.diff(offsets)), device=device)
    train_mask = (fold_id >= 0) & (targets >= 0)
    val = [i for i, f in enumerate(indices) if f < 0]
    auto_g = [data.targets[i][~data.human[i]] for i in range(len(rows))]
    median = float(np.median(np.concatenate([g for g, f in zip(auto_g, indices, strict=True) if f >= 0])))
    baseline = float(np.mean([np.mean(abs(median - auto_g[i])) for i in val]))
    manual = torch.as_tensor(np.concatenate(data.human), device=device)
    n_human = int((train_mask & manual).sum().item())
    n_auto = int((train_mask & ~manual).sum().item())
    approved = torch.as_tensor(np.repeat([r["corrections_approved"] for r in rows], np.diff(offsets)), device=device)
    unapproved_human = train_mask & manual & ~approved
    extra_count = int(unapproved_human.sum().item())
    require(n_auto + n_human == len(data), "inconsistent Value eligibility")
    print("TRAIN_FRAMES", n_auto, n_human, flush=True)

    @torch.no_grad()
    def evaluate(net):
        net.eval()
        auto_errors, human_errors = {}, {}
        for i in val:
            # Select by held-out autonomous MAE as in round 1. Report assisted success separately.
            start, stop = int(offsets[i]), int(offsets[i + 1])
            v = (
                torch.cat(
                    [
                        net.predict(
                            features_all[j : min(stop, j + batch)],
                            states[j : min(stop, j + batch)],
                            manual[j : min(stop, j + batch)],
                        )
                        for j in range(start, stop, batch)
                    ]
                )
                .cpu()
                .numpy()
            )
            diff = abs(v - data.targets[i])
            auto_errors[rows[i]["name"]] = float(np.mean(diff[~data.human[i]]))
            selected = data.human[i] & np.isfinite(data.targets[i])
            if selected.any():
                human_errors[rows[i]["name"]] = float(np.mean(diff[selected]))
        return {
            "val_mae": float(np.mean(list(auto_errors.values()))),
            "per_episode": auto_errors,
            "assisted_val_mae": float(np.mean(list(human_errors.values()))) if human_errors else None,
            "assisted_errors": human_errors,
        }

    def fit(path, exclude, *, control=False, trial_seed=seed):
        local_seed = trial_seed if exclude is None else trial_seed + 1 + exclude
        torch.manual_seed(local_seed)
        index = torch.where(train_mask if exclude is None else train_mask & (fold_id != exclude))[0]
        require(len(index) > 0, "empty value fit")
        if control:
            # Replace *only* the additional human samples, preserving the number and order of updates.
            choices = torch.where(train_mask & manual & approved)[0].cpu().numpy()
            require(len(choices) > 0 and extra_count > 0, "need both types of human successes to compare")
            draw = np.random.default_rng(local_seed).choice(choices, extra_count, replace=True)
            index[unapproved_human[index]] = torch.as_tensor(draw, device=device)
        subset = states.index_select(0, index)
        net = ValueHead(subset.mean(0), subset.std(0, unbiased=False), separate=not shared_head).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
        history = []
        best = float("inf")
        for epoch in range(1, epochs + 1):
            net.train()
            order = index[torch.randperm(len(index), device=device)]
            accum = torch.zeros((), device=device)
            for samples in order.split(batch):
                logits = net(
                    features_all.index_select(0, samples),
                    states.index_select(0, samples),
                    manual.index_select(0, samples),
                )
                loss = functional.cross_entropy(logits, targets.index_select(0, samples))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                accum += loss.detach() * len(samples)
            rec = {"epoch": epoch, "cross_entropy": float(accum.item() / len(index))}
            if exclude is None:
                rec.update(evaluate(net))
                if rec["val_mae"] < best:
                    best = rec["val_mae"]
                    if path is not None:
                        torch.save(net.state_dict(), path)
            history.append(rec)
            print(
                "epoch",
                local_seed,
                "approved-only" if control else "all",
                exclude,
                epoch,
                rec["cross_entropy"],
                rec.get("val_mae"),
                flush=True,
            )
        if exclude is not None:
            # Fixed epoch count: no training placement or validation score selects its own tagger.
            torch.save(net.state_dict(), path)
        return history, len(index)

    with new_directory(output) as tmp:
        history, _ = fit(tmp / "value.pt", None)
        best = min(history, key=lambda h: h["val_mae"])
        if compare_approved:
            pairs = []
            for number in (seed, seed + 101, seed + 202):
                full = history if number == seed else fit(None, None, trial_seed=number)[0]
                baseline_history = fit(None, None, control=True, trial_seed=number)[0]
                pairs.append({"seed": number, "all_successes": full, "approved_only": baseline_history})
            (tmp / "comparison.json").write_text(json.dumps(pairs, indent=2, allow_nan=False) + "\n")
        details = []
        for fold in range(folds):
            target = tmp / f"fold-{fold}.pt"
            hist, count = fit(target, fold)
            details.append(
                {
                    "fold": fold,
                    "sha256": sha256(target),
                    "train_frames": count,
                    "excluded_groups": sorted(k for k, v in assignments.items() if v == fold),
                    "train_ce": [h["cross_entropy"] for h in hist],
                }
            )
        result = {
            "schema": 1,
            "value_model": value.SIGLIP_ID,
            "separate_assisted_head": not shared_head,
            "target_rule": value.TARGET_RULE,
            "encoder": FEATURE_ID,
            "backbone_sha256": data.backbone_sha256,
            "feature_hashes": data.feature_hashes,
            "manifest_sha256": sha256(root / "manifest.json"),
            "value_sha256": sha256(tmp / "value.pt"),
            "seed": seed,
            "epochs": epochs,
            "batch": batch,
            "limit": limit,
            "horizon": HORIZON,
            "train_frames": len(data),
            "train_autonomous_frames": n_auto,
            "train_assisted_frames": n_human,
            "train_unapproved_assisted_frames": extra_count,
            "bins": value.BINS,
            "value_range": [-1.0, 0.0],
            "reward_scale": value.reward_scale(limit),
            "time_cost": -1 / value.reward_scale(limit),
            "terminal_failure": -limit / value.reward_scale(limit),
            "terminal_success": 0.0,
            "train_median_return": median,
            "constant_val_mae": baseline,
            "best_epoch": best["epoch"],
            "best_val_mae": best["val_mae"],
            "validation": history,
            "scoring": "out_of_fold",
            "folds": details,
            "group_folds": assignments,
        }
        (tmp / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("best", best["epoch"], best["val_mae"], "baseline", baseline, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shared-head", action="store_true", help="ablation: use one return head for both sources")
    parser.add_argument(
        "--compare-approved", action="store_true", help="three paired, equal-budget Value-only comparisons"
    )
    train(**vars(parser.parse_args()))
