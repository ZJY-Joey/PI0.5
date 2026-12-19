"""Segment-level Value supervision and window filtering. CNN retained as an explicit baseline."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from openpi.training.recap import HORIZON
from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import verify_rollout
from openpi.training.recap.real.prepare import check_split
from openpi.training.recap.real.review import LABEL_RULE
from openpi.training.recap.real.review import exclusion
from openpi.training.recap.real.review import verify_review
from openpi.training.recap.real.vision import load_features

BINS = 201
MODEL_ID = f"dual-rgb-state-{BINS}"
POST_QUANTILE = 0.60
SIGLIP_ID = "frozen-pi05-siglip-state-201-v1"
TARGET_RULE = "autonomous_and_independent_assisted_success_v2"


def reward_scale(limit):
    """C_fail = limit. The worst raw return is -(2 * limit - 1). Never clip it."""
    require(type(limit) is int and limit > 0, "invalid time budget")
    return 2 * limit


def bin_indices(target):
    """Quantize normalized autonomous returns, rejecting out-of-range values."""
    require(np.isfinite(target).all() and np.all((target >= -1) & (target <= 0)), "invalid normalized return")
    return np.rint((target + 1) * (BINS - 1)).astype(np.int64)


def segments(human):
    edges = np.r_[0, np.where(human[:-1] != human[1:])[0] + 1, len(human)]
    return itertools.pairwise(edges)


def returns(row, human, limit):
    """Only the terminal human segment can claim assisted success. Never bridge a takeover."""
    require(0 < len(human) <= limit, "episode outside common time budget")
    target = np.full(len(human), np.nan, dtype=np.float32)
    for start, end in segments(human):
        if human[start]:
            if not (row.get("assisted") and end == len(human)) or row.get("review", {}).get("protective_stop"):
                continue
            complete = True  # Value is state supervision, independent of approval for imitation.
        else:
            complete = end == len(human) and row["success"]
        # Terminal reward replaces the last time cost: zero on success, -limit on failure.
        cost = (end - 1 - np.arange(start, end)) + (0 if complete else limit)
        target[start:end] = -cost / reward_scale(limit)
    return target


def advantages(row, human, values, limit):
    """Raw n-step scores for diagnostics. Only label_windows selects samples for policy training."""
    target = returns(row, human, limit)
    starts = []
    for lo, hi in segments(human):
        if human[lo] and not row["corrections_approved"]:
            continue
        for start in range(lo, hi - HORIZON + 1):
            end = start + HORIZON
            if human[lo]:
                advantage = None  # Reviewed human corrections get a positive condition directly.
            else:
                after = values[end] - HORIZON / reward_scale(limit) if end < hi else target[start]
                advantage = float(after - values[start])
            starts.append((start, advantage))
    return starts


def label_windows(rows, windows, *, quantile, manual_drops=None):
    """Excluded windows must not influence calibration, positive labels or dropout samples."""
    by_name = {row["name"]: row for row in rows}
    kept = []
    dropped = Counter()
    for w in windows:
        name = w["name"]
        drops = manual_drops.get(name) if manual_drops is not None else None
        reason = exclusion(by_name[name], w["start"], w["human"], manual_drops=drops)
        if reason:
            dropped[reason] += 1
        else:
            kept.append(w)
    autonomous = [w for w in kept if not w["human"]]
    scores = np.array([w["advantage"] for w in autonomous])
    require(len(scores) and np.isfinite(scores).all(), "no valid autonomous windows")
    threshold = float(np.quantile(scores, quantile))
    for w in kept:
        w["positive"] = w["human"] or w["advantage"] > threshold
    return kept, {
        "label_rule": LABEL_RULE,
        "threshold": threshold,
        "reference_episodes": len({w["name"] for w in autonomous}),
        "autonomous_windows": len(autonomous),
        "autonomous_positive": sum(w["positive"] for w in autonomous),
        "manual_windows": len(kept) - len(autonomous),
        "timeout_windows_dropped": dropped["timeout"],
        "excluded_windows": dict(dropped),
    }


class ValueNet(nn.Module):
    """Small shared RGB encoder + robot state, single fixed task. No outcome/time/source inputs."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std).clamp_min(1e-4))
        self.register_buffer("bins", torch.linspace(-1, 0, BINS))
        layers = []
        for channels, out in ((3, 16), (16, 32), (32, 64)):
            layers.extend([nn.Conv2d(channels, out, 5, stride=2, padding=2), nn.GroupNorm(4, out), nn.SiLU()])
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 4)))
        self.head = nn.Sequential(nn.Linear(2 * 64 * 12 + 7, 128), nn.SiLU(), nn.Dropout(0.15), nn.Linear(128, BINS))

    def forward(self, images, state):
        # NHWC, two views kept in a fixed order.
        x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1
        x = functional.avg_pool2d(x, 2)
        features = self.encoder(x).reshape(len(state), -1)
        return self.head(torch.cat((features, (state - self.mean) / self.std), dim=1))

    def predict(self, images, state):
        return self(images, state).softmax(-1) @ self.bins


class Frames(torch.utils.data.Dataset):
    def __init__(self, root, rows, limit, features=None):
        self.items = []
        self.backbone_sha256 = None
        self.feature_hashes = {}
        self.images = []
        self.states = []
        self.human = []
        self.targets = []
        self.classes = []
        for ep, r in enumerate(rows):
            name = r["name"]
            require(r["kind"] == "rollout" and Path(name).name == name, "only prepared rollouts allowed")
            verify_rollout(root / "cache", r)
            with np.load(root / "cache" / f"{name}.npz", allow_pickle=False) as z:
                human = z["human"]
                verify_review(r, human)
                target = returns(r, human, limit)
                require(
                    human.dtype == bool and human.shape == (r["length"],) and not human[0], "invalid control owners"
                )
                require(z["state"].shape == (len(human), 7) and np.isfinite(z["state"]).all(), "invalid state")
                self.states.append(z["state"])
            self.human.append(human)
            self.targets.append(target)
            classes = np.full(len(human), -1, dtype=np.int64)
            eligible = np.isfinite(target)
            classes[eligible] = bin_indices(target[eligible])
            self.classes.append(classes)
            if features is None:
                self.images.append(np.load(root / "cache" / f"{name}.npy", mmap_mode="r"))
            else:
                array, info = load_features(features, r, self.backbone_sha256)
                self.backbone_sha256 = info["backbone_sha256"]
                self.feature_hashes[name] = info["features_sha256"]
                self.images.append(array)
            if r["split"] == "train":
                self.items.extend((ep, int(t)) for t in np.flatnonzero(eligible))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        ep, t = self.items[index]
        return self.images[ep][t].copy(), self.states[ep][t], self.classes[ep][t]

    @torch.no_grad()
    def predict(self, net, ep, device, batch):
        values = []
        for t in range(0, len(self.states[ep]), batch):
            img = torch.tensor(self.images[ep][t : t + batch], device=device)
            state = torch.as_tensor(self.states[ep][t : t + batch], device=device)
            if getattr(net, "assisted_head", None) is not None:
                manual = torch.as_tensor(self.human[ep][t : t + batch], device=device)
                prediction = net.predict(img, state, manual)
            else:
                prediction = net.predict(img, state)
            values.append(prediction.cpu().numpy())
        return np.concatenate(values)


def open_data(root, features=None):
    rows = read_json(root / "manifest.json")
    check_split(rows)
    limit = rows[0]["limit"]
    return rows, limit, Frames(root, rows, limit, features)


def train(root, output, *, device="cpu", epochs=8, batch=32, seed=42):
    require(epochs > 0 and batch > 0, "invalid training arguments")
    torch.manual_seed(seed)
    rows, limit, data = open_data(root)
    for split in ("train", "val"):
        if len({r["success"] for r in rows if r["split"] == split}) < 2:
            print(f"WARNING: {split} lacks autonomous success or failure. Review before policy training.")
    stats = np.stack([data.states[i][t] for i, t in data.items])
    train_median = float(np.median([data.targets[i][t] for i, t in data.items]))
    net = ValueNet(stats.mean(0), stats.std(0))
    net.to(device)
    if torch.device(device).type == "cpu":
        net.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True)
    validation = [i for i, r in enumerate(rows) if r["split"] == "val"]
    baseline = float(np.mean([np.mean(abs(train_median - data.targets[i][~data.human[i]])) for i in validation]))
    best = float("inf")
    with new_directory(output) as tmp:
        checkpoint = tmp / "value.pt"
        history = []
        for epoch in range(1, epochs + 1):
            net.train()
            for step, (images, states, target) in enumerate(loader, 1):
                logits = net(images.to(device), states.to(device))
                loss = functional.cross_entropy(logits, target.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 250 == 0 or step == len(loader):
                    print(f"epoch {epoch} step {step}/{len(loader)} cross_entropy {loss.item():.5f}")
            net.eval()
            errors = {}
            for ep in validation:
                predicted = data.predict(net, ep, device, batch)
                auto = ~data.human[ep]
                errors[rows[ep]["name"]] = float(np.mean(abs(predicted[auto] - data.targets[ep][auto])))
            mae = float(np.mean(list(errors.values())))
            require(np.isfinite(mae), "invalid validation loss")
            history.append({"epoch": epoch, "val_mae": mae, "per_episode": errors})
            print(f"epoch {epoch}: held-out mean episode MAE {mae:.5f}")
            if mae < best:
                best = mae
                torch.save(net.state_dict(), checkpoint)
        if best >= baseline:
            print("WARNING: held-out MAE did not beat the training-median baseline. Inspect labels before fine-tuning.")
        report = {
            "schema": 1,
            "seed": seed,
            "batch": batch,
            "train_frames": len(data),
            "limit": limit,
            "horizon": HORIZON,
            "manifest_sha256": sha256(root / "manifest.json"),
            "value_sha256": sha256(checkpoint),
            "validation": history,
            "best_epoch": min(history, key=lambda r: r["val_mae"])["epoch"],
            "best_val_mae": best,
            "train_median_return": train_median,
            "constant_val_mae": baseline,
            "value_model": MODEL_ID,
            "target_rule": TARGET_RULE,
            "bins": BINS,
            "value_range": [-1.0, 0.0],
            "reward_scale": reward_scale(limit),
            "time_cost": -1 / reward_scale(limit),
            "terminal_failure": -limit / reward_scale(limit),
            "terminal_success": 0.0,
        }
        (tmp / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    train(**vars(parser.parse_args()))
