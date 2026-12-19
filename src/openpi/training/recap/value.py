"""Train a real-only distributional value model and label 50-command windows for the policy."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from openpi.training.recap import DEFAULT_VALUE_LIMIT
from openpi.training.recap import HORIZON
from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import verify_rollout
from openpi.training.recap.prepare import check_split

BINS = 101


def segments(human):
    edges = np.r_[0, np.where(human[:-1] != human[1:])[0] + 1, len(human)]
    return itertools.pairwise(edges)


def returns(row, human, limit):
    """Unit time cost. Takeover terminates an autonomous attempt even if later rescued."""
    require(0 < len(human) <= limit, "episode outside common time budget")
    target = np.full(len(human), np.nan, dtype=np.float32)
    for start, end in segments(human):
        if human[start]:
            continue
        complete = end == len(human) and (row["success"] or row["assisted"])
        # Terminal reward replaces the last time cost: zero on success, -limit on failure.
        target[start:end] = -(end - 1 - np.arange(start, end)) / limit - float(not complete)
    return target


def advantages(row, human, values, limit):
    """A_n = sum(r) + V(t+n) - V(t), with no bootstrapping across resets or source switches."""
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
                after = values[end] - HORIZON / limit if end < hi else target[start]
                advantage = float(after - values[start])
            starts.append((start, advantage))
    return starts


class ValueNet(nn.Module):
    """Small shared RGB encoder + robot state, single fixed task. No outcome/time/source inputs."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std).clamp_min(1e-4))
        self.register_buffer("bins", torch.linspace(-2, 0, BINS))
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
    def __init__(self, root, rows, limit):
        self.items = []
        self.images = []
        self.states = []
        self.human = []
        self.targets = []
        for ep, r in enumerate(rows):
            name = r["name"]
            require(r["kind"] == "rollout" and Path(name).name == name, "only prepared real rollouts allowed")
            verify_rollout(root / "cache", r)
            with np.load(root / "cache" / f"{name}.npz", allow_pickle=False) as z:
                human = z["human"]
                target = returns(r, human, limit)
                self.states.append(z["state"])
            self.human.append(human)
            self.targets.append(target)
            self.images.append(np.load(root / "cache" / f"{name}.npy", mmap_mode="r"))
            if r["split"] == "train":
                self.items.extend((ep, int(t)) for t in np.flatnonzero(~human))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        ep, t = self.items[index]
        return self.images[ep][t].copy(), self.states[ep][t], self.targets[ep][t]

    @torch.no_grad()
    def predict(self, net, ep, device, batch):
        values = []
        for t in range(0, len(self.states[ep]), batch):
            img = torch.tensor(self.images[ep][t : t + batch], device=device)
            state = torch.as_tensor(self.states[ep][t : t + batch], device=device)
            values.append(net.predict(img, state).cpu().numpy())
        return np.concatenate(values)


def train(root, output, *, device="cpu", epochs=8, batch=32, limit=DEFAULT_VALUE_LIMIT, quantile=0.7, seed=42):
    require(epochs > 0 and batch > 0 and 0 < quantile < 1, "invalid training arguments")
    torch.manual_seed(seed)
    rows = read_json(root / "manifest.json")
    check_split(rows)
    for split in ("train", "val"):
        outcomes = {r["success"] for r in rows if r["split"] == split}
        if len(outcomes) < 2:
            print(f"WARNING: {split} lacks autonomous success or failure. Review before policy training.")
    data = Frames(root, rows, limit)
    stats = np.stack([data.states[i][t] for i, t in data.items])
    net = ValueNet(stats.mean(0), stats.std(0)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True)
    validation = [i for i, r in enumerate(rows) if r["split"] == "val"]
    best = float("inf")
    with new_directory(output) as tmp:
        checkpoint = tmp / "value.pt"
        history = []
        for epoch in range(epochs):
            net.train()
            for images, states, target in loader:
                logits = net(images.to(device), states.to(device))
                labels = ((target.to(device) + 2) * ((BINS - 1) / 2)).round().long()
                loss = functional.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
            net.eval()
            errors = {}
            for ep in validation:
                predicted = data.predict(net, ep, device, batch)
                errors[rows[ep]["name"]] = float(np.nanmean(abs(predicted - data.targets[ep])))
            mae = float(np.mean(list(errors.values())))
            require(np.isfinite(mae), "invalid validation loss")
            history.append({"epoch": epoch + 1, "val_mae": mae, "per_episode": errors})
            print(f"epoch {epoch + 1}: held-out mean episode MAE {mae:.5f}")
            if mae < best:
                best = mae
                torch.save(net.state_dict(), checkpoint)
        net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        windows = []
        diagnostic = []
        for i, row in enumerate(rows):
            values = data.predict(net, i, device, batch)
            require(np.isfinite(values).all(), "nonfinite value predictions")
            diagnostic.append(
                {
                    "name": row["name"],
                    "split": row["split"],
                    "autonomous_success": row["success"],
                    "first_v": float(values[0]),
                    "last_autonomous_v": float(values[np.flatnonzero(~data.human[i])[-1]]),
                }
            )
            if row["split"] != "train":
                continue
            for t, a in advantages(row, data.human[i], values, limit):
                windows.append({"name": row["name"], "start": t, "advantage": a, "human": a is None})
        policy_adv = np.array([x["advantage"] for x in windows if not x["human"]])
        require(len(policy_adv) and np.isfinite(policy_adv).all(), "no valid autonomous windows")
        threshold = float(np.quantile(policy_adv, quantile))
        for w in windows:
            w["positive"] = w["human"] or w["advantage"] > threshold
        positives = sum(w["positive"] and not w["human"] for w in windows)
        require(0 < positives < len(policy_adv), "degenerate autonomous advantage labels")
        report = {
            "schema": 1,
            "seed": seed,
            "limit": limit,
            "horizon": HORIZON,
            "quantile": quantile,
            "threshold": threshold,
            "autonomous_positive": positives,
            "autonomous_windows": len(policy_adv),
            "manual_windows": len(windows) - len(policy_adv),
            "manifest_sha256": sha256(root / "manifest.json"),
            "value_sha256": sha256(checkpoint),
            "validation": history,
            "best_epoch": min(history, key=lambda r: r["val_mae"])["epoch"],
            "best_val_mae": best,
            "value_model": "dual-rgb-state-101",
            "time_cost": -1 / limit,
            "terminal_failure": -1.0,
            "terminal_success": 0.0,
            "episodes": diagnostic,
        }
        labels = tmp / "windows.jsonl"
        labels.write_text("".join(json.dumps(w, allow_nan=False) + "\n" for w in windows))
        report["windows_sha256"] = sha256(labels)
        (tmp / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(
            f"{positives}/{len(policy_adv)} positive autonomous and {report['manual_windows']} reviewed correction windows"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_VALUE_LIMIT, help="Value time budget in recorded steps (default: %(default)s)"
    )
    parser.add_argument("--quantile", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    train(**vars(parser.parse_args()))
