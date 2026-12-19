"""Fit a distributional value model on autonomous frames and label 50-command policy windows."""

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
from openpi.training.recap import replay
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import timeout_end
from openpi.training.recap import verify_rollout
from openpi.training.recap.prepare import check_split

BINS = 201
MODEL_ID = f"dual-rgb-state-{BINS}"
POST_QUANTILE = 0.60
LABEL_RULE = "drop_autonomous_timeout_end_v1"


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
    """Unit time cost. Takeover terminates an autonomous attempt even if later rescued."""
    require(0 < len(human) <= limit, "episode outside common time budget")
    target = np.full(len(human), np.nan, dtype=np.float32)
    for start, end in segments(human):
        if human[start]:
            continue
        complete = end == len(human) and (row["success"] or row["assisted"])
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


def label_windows(rows, windows, *, quantile):
    """Drop the autonomous timeout-ending window before fitting the cutoff or assigning any labels."""
    by_name = {row["name"]: row for row in rows}
    kept = [w for w in windows if w["human"] or not timeout_end(by_name[w["name"]], w["start"])]
    dropped = len(windows) - len(kept)
    autonomous = [w for w in kept if not w["human"]]
    scores = np.array([w["advantage"] for w in autonomous])
    require(len(scores) and np.isfinite(scores).all(), "no valid autonomous windows")
    reference = [w for w in autonomous if by_name[w["name"]].get("advantage_reference", True)]
    require(reference, "no eligible autonomous windows for threshold calibration")
    threshold = float(np.quantile([w["advantage"] for w in reference], quantile))
    for w in kept:
        w["positive"] = w["human"] or w["advantage"] > threshold
    return kept, {
        "label_rule": LABEL_RULE,
        "threshold": threshold,
        "reference_episodes": len({w["name"] for w in reference}),
        "reference_windows": len(reference),
        "reference_positive": sum(w["positive"] for w in reference),
        "autonomous_windows": len(autonomous),
        "autonomous_positive": sum(w["positive"] for w in autonomous),
        "manual_windows": len(kept) - len(autonomous),
        "timeout_windows_dropped": dropped,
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
    def __init__(self, root, rows, limit):
        self.items = []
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
                target = returns(r, human, limit)
                self.states.append(z["state"])
            self.human.append(human)
            self.targets.append(target)
            classes = np.full(len(human), -1, dtype=np.int64)
            classes[~human] = bin_indices(target[~human])
            self.classes.append(classes)
            self.images.append(np.load(root / "cache" / f"{name}.npy", mmap_mode="r"))
            if r["split"] == "train":
                self.items.extend((ep, int(t)) for t in np.flatnonzero(~human))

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
            values.append(net.predict(img, state).cpu().numpy())
        return np.concatenate(values)


def train(
    root,
    output,
    *,
    device="cpu",
    epochs=8,
    batch=32,
    limit=DEFAULT_VALUE_LIMIT,
    quantile=POST_QUANTILE,
    seed=42,
    initial=None,
):
    require(epochs > 0 and batch > 0 and 0 < quantile < 1, "invalid training arguments")
    torch.manual_seed(seed)
    rows = read_json(root / "manifest.json")
    check_split(rows)
    for split in ("train", "val"):
        outcomes = {r["success"] for r in rows if r["split"] == split}
        if len(outcomes) < 2:
            print(f"WARNING: {split} lacks autonomous success or failure. Review before policy training.")
    initial_hash = None
    if initial is not None:
        previous = read_json(initial / "report.json")
        initial_hash = sha256(initial / "value.pt")
        require(
            previous["value_sha256"] == initial_hash
            and previous["limit"] == limit
            and previous["horizon"] == HORIZON
            and previous["value_model"] == MODEL_ID
            and previous.get("bins") == BINS
            and previous.get("reward_scale") == reward_scale(limit),
            "incompatible initial value model",
        )
    print(f"Checking {len(rows)} rollouts in {root}")
    data = Frames(root, rows, limit)
    if initial is None:
        stats = np.stack([data.states[i][t] for i, t in data.items])
        net = ValueNet(stats.mean(0), stats.std(0))
    else:
        # Preserve the state normalization learned in the first round.
        state = torch.load(initial / "value.pt", map_location="cpu", weights_only=True)
        net = ValueNet(state["mean"], state["std"])
        net.load_state_dict(state)
    net.to(device)
    if torch.device(device).type == "cpu":
        net.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    mix = replay.Mix.from_rows(rows)
    sampler = replay.FrameSampler(rows, data.items, mix, seed) if mix else None
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=mix is None, sampler=sampler)
    if mix:
        print(f"Replay source episodes {mix.episodes}, total frame draws {mix.cumulative(epochs * len(data))}")
    validation = [i for i, r in enumerate(rows) if r["split"] == "val"]
    best = float("inf")
    with new_directory(output) as tmp:
        checkpoint = tmp / "value.pt"
        history = []
        # Evaluate the incoming model on exactly the same validation set as each new candidate.
        for epoch in range(0 if initial is not None else 1, epochs + 1):
            if epoch:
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
                errors[rows[ep]["name"]] = float(np.nanmean(abs(predicted - data.targets[ep])))
            mae = float(np.mean(list(errors.values())))
            require(np.isfinite(mae), "invalid validation loss")
            history.append({"epoch": epoch, "val_mae": mae, "per_episode": errors})
            print(f"epoch {epoch}: held-out mean episode MAE {mae:.5f}")
            if mae < best:
                best = mae
                torch.save(net.state_dict(), checkpoint)
        net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        windows = []
        diagnostic = []
        predictions = {}
        for i, row in enumerate(rows):
            values = data.predict(net, i, device, batch)
            require(np.isfinite(values).all(), "nonfinite value predictions")
            predictions[row["name"]] = values
            if (i + 1) % 100 == 0:
                print(f"scored {i + 1}/{len(rows)} episodes")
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
        windows, label_stats = label_windows(rows, windows, quantile=quantile)
        positives = label_stats["autonomous_positive"]
        require(0 < positives < label_stats["autonomous_windows"], "degenerate autonomous advantage labels")
        report = {
            "schema": 1,
            "seed": seed,
            "batch": batch,
            "train_frames": len(data),
            "initial_value_sha256": initial_hash,
            "limit": limit,
            "horizon": HORIZON,
            "quantile": quantile,
            **label_stats,
            "manifest_sha256": sha256(root / "manifest.json"),
            "value_sha256": sha256(checkpoint),
            "validation": history,
            "best_epoch": min(history, key=lambda r: r["val_mae"])["epoch"],
            "best_val_mae": best,
            "value_model": MODEL_ID,
            "bins": BINS,
            "value_range": [-1.0, 0.0],
            "reward_scale": reward_scale(limit),
            "time_cost": -1 / reward_scale(limit),
            "terminal_failure": -limit / reward_scale(limit),
            "terminal_success": 0.0,
            "episodes": diagnostic,
        }
        if mix:
            report["source_episodes"] = mix.episodes
            report["source_draws"] = mix.cumulative(epochs * len(data))
        labels = tmp / "windows.jsonl"
        with labels.open("w") as stream:
            for window in windows:
                stream.write(json.dumps(window, allow_nan=False) + "\n")
        np.savez(tmp / "predictions.npz", **predictions)
        report["predictions_sha256"] = sha256(tmp / "predictions.npz")
        report["windows_sha256"] = sha256(labels)
        (tmp / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(
            f"{positives}/{report['autonomous_windows']} positive autonomous windows, "
            f"{report['manual_windows']} reviewed corrections, {report['timeout_windows_dropped']} timeouts dropped"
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
    parser.add_argument("--quantile", type=float, default=POST_QUANTILE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial", type=Path, help="Previous label directory with value.pt and report.json")
    train(**vars(parser.parse_args()))
