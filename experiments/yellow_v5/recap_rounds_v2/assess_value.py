"""Small paired architecture comparison. Reads completed D/V caches only, never writes a training checkpoint."""

import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import value
from openpi.training.recap.prepare import check_split
import torch
from torch import nn


def candidate(mean, std, mode):
    net = value.ValueNet(mean, std)
    if mode == "clock":
        net.head[0] = nn.Linear(2 * 64 * 12 + 8, 128)
    elif mode == "wide":
        layers = []
        for c, k in ((3, 32), (32, 64), (64, 128)):
            layers.extend([nn.Conv2d(c, k, 5, stride=2, padding=2), nn.GroupNorm(4, k), nn.SiLU()])
        net.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 4)))
        net.head = nn.Sequential(
            nn.Linear(2 * 128 * 12 + 7, 256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, value.BINS)
        )
    return net.to(memory_format=torch.channels_last)


def frames(root, rows, mode, split, seed):
    # Randomize training phase on a fixed 50-tick grid. Scoring uses matching
    # starts every 50 ticks plus the terminal window, with no future inputs.
    rng = np.random.default_rng(seed)
    x, y, s, spans = [], [], [], []
    offset = 0
    for r in rows:
        name = r["name"]
        m = r["length"]
        with np.load(root / "cache" / (name + ".npz")) as z:
            require(not z["human"].any(), "autonomous only")
            states = z["state"]
        target = value.returns(r, np.zeros(m, dtype=bool), 900)
        t = np.arange(rng.integers(50), m, 50) if split == "train" else np.unique(np.r_[np.arange(0, m, 50), m - 50])
        image = np.load(root / "cache" / (name + ".npy"), mmap_mode="r")
        x.append(image[t])
        y.append(target[t])
        obs = states[t]
        if mode == "clock":
            obs = np.column_stack((obs, t.astype("f") / 900))
        s.append(obs)
        spans.append((r, t, slice(offset, offset + len(t))))
        offset += len(t)
    return (torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(s)), np.concatenate(y), spans)


@torch.no_grad()
def predict(model, data):
    x, s, _, _ = data
    model.eval()
    return np.concatenate([model.predict(x[i : i + 128], s[i : i + 128]).numpy() for i in range(0, len(s), 128)])


def metrics(pred, data):
    _, _, target, spans = data
    err = {}
    signed = []
    truth = []
    scores = []
    for row, t, sl in spans:
        err[row["name"]] = float(abs(pred[sl] - target[sl]).mean())
        signed.append(row["success"])
        if 200 in t:
            truth.append(row["success"])
            scores.append(pred[sl][t == 200][0])
    er = np.array(list(err.values()))
    ix = np.array(signed)
    tp = np.array(scores)[np.array(truth)]
    tn = np.array(scores)[~np.array(truth)]
    delta = tp[:, None] - tn[None, :]
    return {
        "mae": float(er.mean()),
        "success": float(er[ix].mean()),
        "timeout": float(er[~ix].mean()),
        "auc_200": float((delta > 0).mean() + 0.5 * (delta == 0).mean()),
        "n_at_200": [len(tp), len(tn)],
        "per_episode": err,
    }


def advantage_predictions(p, data):
    for r, t, sl in data[3]:
        v = p[sl]
        y = data[2][sl]
        ends = t + 50
        i = np.flatnonzero(ends < r["length"])
        # The extra final-window start is the only off-grid point.
        adv = v[np.searchsorted(t, ends[i])] - 50 / 1800 - v[i]
        terminal = (y - v)[ends == r["length"]][0]
        yield r, adv, terminal


def run(root, dest, mode, seed):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "diagnostic must stay on CPU")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    rows = read_json(root / "manifest.json")
    check_split(rows)
    require(value.BINS == 201 and value.reward_scale(900) == 1800, "wrong value implementation")
    d = [r for r in rows if r["split"] == "train"]
    v = [r for r in rows if r["split"] == "val"]
    assert len({r["scene_sha256"] for r in v}) == 16
    assert not {r["scene_sha256"] for r in d} & {r["scene_sha256"] for r in v}
    train = frames(root, d, mode, "train", seed)
    val = frames(root, v, mode, "val", seed)
    x, s, y, _ = train
    net = candidate(s.mean(0), s.std(0, unbiased=False), mode)
    classes = torch.from_numpy(value.bin_indices(y))
    print("inputs", mode, len(x), len(val[0]), "parameters", sum(a.numel() for a in net.parameters()), flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    rng = np.random.default_rng(seed)
    history = []
    best = None
    torch.manual_seed(seed)
    for epoch in range(1, 9):
        then = time.monotonic()
        net.train()
        order = rng.permutation(len(x))
        for i in range(0, len(x), 128):
            ids = order[i : i + 128]
            loss = nn.functional.cross_entropy(net(x[ids], s[ids]), classes[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        stats = metrics(predict(net, val), val)
        if best is None or stats["mae"] < best["mae"]:
            best = stats | {"epoch": epoch}
            weights = copy.deepcopy(net.state_dict())
        history.append({k: z for k, z in stats.items() if k != "per_episode"})
        print(epoch, history[-1], round(time.monotonic() - then, 2), flush=True)
    net.load_state_dict(weights)
    recent = [r for r in d if r["step"] == max(t["step"] for t in d)]
    ref = frames(root, recent, mode, "eval", seed)
    tau = float(
        np.quantile(
            np.concatenate([np.r_[a, last] for _, a, last in advantage_predictions(predict(net, ref), ref)]), 0.6
        )
    )
    end = Counter()
    for row, _, last in advantage_predictions(predict(net, val), val):
        tag = "success" if row["success"] else "timeout"
        end[tag] += 1
        end[tag + "_positive"] += int(last > tau)
    summary = {
        "mode": mode,
        "seed": seed,
        "train": len(d),
        "val": len(v),
        "train_frames": len(y),
        "val_frames": len(val[0]),
        "n_parameters": sum(a.numel() for a in net.parameters()),
        "best": best,
        "history": history,
        "tau": tau,
        "end": dict(end),
        "manifest_sha256": sha256(root / "manifest.json"),
        "value_code_sha256": sha256(Path(value.__file__)),
    }
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("DONE", mode, best["epoch"], end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("mode", choices=["base", "wide", "clock"])
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
