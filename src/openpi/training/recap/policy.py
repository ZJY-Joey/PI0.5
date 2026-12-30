"""Warm-start from a V5 DAgger policy, keeping supervised replay separate from advantage conditioning."""

import csv
import dataclasses
import json
import logging
import os
from pathlib import Path
import re

import numpy as np
import torch
import torch.distributed as dist

from openpi.models.model import Observation
from openpi.shared import normalize
from openpi.training import data_loader as dl
from openpi.training import yellow_v3 as yellow
from openpi.training.recap import HORIZON
from openpi.training.recap import PROMPT
from openpi.training.recap import read_json
from openpi.training.recap import replay
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import timeout_end
from openpi.training.recap import verify_rollout

SOURCES = ("sim", "correction", "demo", "rollout")
DAGGER_CONFIG = "pi05_ur10e_yellow_v5_sim"
DAGGER_STATS = "assets/yellow_v5/train/norm_stats.json"
# Global counts and objective mass. Each enabled factor replaces ordinary sim replay.
RECIPES = {
    "base": ((29, 0, 3, 0), (0.90, 0.00, 0.10, 0.00)),
    "sim": ((23, 6, 3, 0), (0.70, 0.20, 0.10, 0.00)),
    "recap": ((16, 0, 3, 13), (0.50, 0.00, 0.10, 0.40)),
    "joint": ((10, 6, 3, 13), (0.30, 0.20, 0.10, 0.40)),
}
INDICATOR_DROPOUT = 0.30


def recipe(config):
    return RECIPES[config.name.removeprefix("pi05_ur10e_yellow_v5_")]


def _root(key):
    require(os.environ.get(key), f"missing {key}")
    return Path(os.environ[key])


def _load(root, row):
    name = row["name"]
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", name), "invalid episode name")
    if row["kind"] == "rollout":
        verify_rollout(root / "cache", row)
    path = root / "cache" / name
    n = row["length"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        state, actions = z["state"], z["actions"]
        human = z.get("human", None)
    require(
        state.shape == actions.shape == (n, 7) and np.isfinite(state).all() and np.isfinite(actions).all(),
        f"{name}: invalid actions or states",
    )
    image = path.with_suffix(".npy")
    im = np.load(image, mmap_mode="r")
    require(im.dtype == np.uint8 and im.shape == (n, 2, 168, 224, 3), f"{name}: invalid camera data")
    return (state, actions, image), human


class ExtraPool:
    """Group eligible starts by episode. The sampler chooses episode, then start."""

    def __init__(self, root, rows, starts, *, correction):
        self.episodes = []
        self.mix = None if correction else replay.Mix.from_rows(rows)
        self.groups = {}
        self.choices = []
        self.count = 0
        by_name = {}
        for row in rows:
            name = row["name"]
            require(name not in by_name, "duplicate episode")
            by_name[name] = row
        for name, mapping in sorted(starts.items()):
            row = by_name[name]
            require(
                row["split"] == "train" and row.get("train_allowed", True) is True, "held-out or diagnostic episode"
            )
            item, human = _load(root, row)
            for i, condition in mapping.items():
                require(0 <= i <= row["length"] - HORIZON, f"{name}: incomplete action window")
                if not correction:
                    require(
                        row["kind"] == "rollout"
                        and human is not None
                        and human.dtype == bool
                        and human.shape == (row["length"],),
                        "missing applied control source",
                    )
                    controls = human[i : i + HORIZON]
                    require(
                        np.all(controls == controls[0]) and bool(controls[0]) == condition["human"],
                        f"{name}: mixed control sources",
                    )
                    require(
                        not controls[0] or (row["corrections_approved"] and condition["positive"]),
                        f"{name}: unapproved intervention",
                    )
                    require(
                        controls[0] or not timeout_end(row, i),
                        f"{name}: excluded autonomous timeout window, regenerate labels",
                    )
            if self.mix:
                self.groups.setdefault(row["replay_group"], []).append(len(self.episodes))
            self.episodes.append(item)
            self.choices.append([(i, 0 if correction else (1 if c["positive"] else -1)) for i, c in mapping.items()])
            self.count += len(mapping)
        if self.mix:
            require({k: len(v) for k, v in self.groups.items()} == self.mix.episodes, "missing rollout windows")
        require(self.count > 0, "no trainable windows in active pool")

    def draw(self, rng, group=None):
        if group is None:
            ep = int(rng.integers(len(self.episodes)))
        else:
            options = self.groups[group]
            ep = options[int(rng.integers(len(options)))]
        options = self.choices[ep]
        start, label = options[int(rng.integers(len(options)))]
        return ep, start, label

    def sample(self, ep, t):
        states, actions, images = self.episodes[ep]
        pair = np.zeros((2, 224, 224, 3), np.uint8)
        pair[:, 28:196] = np.load(images, mmap_mode="r")[t]
        return {
            "image": pair[0],
            "wrist_image": pair[1],
            "state": states[t].copy(),
            "actions": actions[t : t + HORIZON].copy(),
            "prompt": PROMPT,
        }


def add_start(starts, name, i, data):
    require(type(i) is int and i not in starts.setdefault(name, {}), "invalid or duplicate window")
    starts[name][i] = data


def corrections(root, parent_hash):
    rows = read_json(root / "manifest.json")
    starts = {}
    cases = set()
    for row in rows:
        case = row["case"]
        require(
            re.fullmatch(r"D[0-9]{3,}", case)
            and int(case[1:]) > 0
            and case not in cases
            and row["kind"] == "sim"
            and row["split"] == "train"
            and row["approved"] is True
            and row.get("train_allowed") is True
            and row["name"] == f"corr_{row['source_policy']}_{case}"
            and row["model_sha256"] == parent_hash,
            "expected approved D branches generated by this parent policy",
        )
        cases.add(case)
    with (root / "starts.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            add_start(starts, row["name"], int(row["local_start"]), None)
    require(set(starts) == {r["name"] for r in rows}, "mismatched correction starts")
    return ExtraPool(root, rows, starts, correction=True)


def rollouts(root, labels):
    report = read_json(labels / "report.json")
    windows = labels / "windows.jsonl"
    require(
        report["schema"] == 1
        and report["horizon"] == HORIZON
        and report["manifest_sha256"] == sha256(root / "manifest.json")
        and report["windows_sha256"] == sha256(windows),
        "stale or mismatched value labels",
    )
    starts = {}
    with windows.open() as file:
        for line in file:
            x = json.loads(line)
            require(type(x["positive"]) is bool and type(x["human"]) is bool, "invalid label")
            add_start(starts, x["name"], x["start"], x)
    pool = ExtraPool(root, read_json(root / "manifest.json"), starts, correction=False)
    if pool.mix:
        require(report.get("source_episodes") == pool.mix.episodes, "value and policy replay sources differ")
        require(
            report.get("bins") == 201
            and report.get("reward_scale") == 2 * report["limit"]
            and report.get("quantile") == 0.60,
            "expected cumulative 201-bin post-training labels",
        )
    return pool


class Order(torch.utils.data.Sampler):
    """Generate a deterministic global batch per update, then shard, including on resume."""

    def __init__(self, raw, counts, seed, rank, world_size, step=0):
        require(sum(counts) == 32 and 0 <= rank < world_size and 32 % world_size == 0, "invalid global batch or rank")
        self.raw, self.counts = raw, counts
        self.seed, self.rank, self.world, self.step = seed, rank, world_size, step

    def __iter__(self):
        while True:
            batch = []
            for src, count in enumerate(self.counts):
                rng = np.random.default_rng([self.seed, self.step, src])
                mix = getattr(self.raw.extra.get(src), "mix", None)
                groups = mix.batch(rng, self.step, count) if mix else [None] * count
                for group in groups:
                    if src in self.raw.extra:
                        pool = self.raw.extra[src]
                        ep, t, label = pool.draw(rng, group) if mix else pool.draw(rng)
                        if label and rng.random() < INDICATOR_DROPOUT:
                            label = 0
                    else:
                        lo, hi = (0, self.raw.old.nsim) if src == 0 else (self.raw.old.nsim, len(self.raw.old))
                        ep, t, label = -1, int(rng.integers(lo, hi)), 0
                    batch.append((src, ep, t, label))
            self.step += 1
            yield from batch[self.rank :: self.world]


class Windows:
    def __init__(self, old, extra):
        self.old, self.extra = old, extra

    def __len__(self):
        return len(self.old) + sum(x.count for x in self.extra.values())

    def __getitem__(self, key):
        src, ep, t, label = key
        sample = self.extra[src].sample(ep, t) if src in self.extra else self.old[t]
        return {**sample, "advantage": label}


class Weighted:
    def __init__(self, raw, cfg):
        self.raw = raw
        self.transformed = dl.transform_dataset(raw, cfg, training=True)

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, key):
        src, _, t, label = key
        weights = np.ones(HORIZON, np.float32)
        if src not in self.raw.extra:
            j = self.raw.old.locate(t)[2]
            weights = self.raw.old.data[j : j + HORIZON, 14].copy()
        return {**self.transformed[key], "step_weight": weights, "source": src, "indicator": label}


def dagger_sources(parent):
    """Identify the producer from the checkpoint itself. The experiment directory may be named v5_base."""
    path = parent / "sources.json"
    require(path.is_file(), f"V5 DAgger parent requires {path}")
    src = read_json(path)
    require(isinstance(src, dict) and src.get("config") == DAGGER_CONFIG, f"expected V5 DAgger ({DAGGER_CONFIG})")
    history = src.get("corrections")
    start, end = src.get("start_step"), src.get("end_step")
    previous_hash = src.get("parent_sha256")
    require(
        type(start) is int
        and type(end) is int
        and 0 <= start < end
        and isinstance(previous_hash, str)
        and re.fullmatch(r"[0-9a-f]{64}", previous_hash)
        and isinstance(history, list)
        and history
        and isinstance(history[-1], dict)
        and history[-1].get("step") == start
        and history[-1].get("model_sha256") == previous_hash
        and type(history[-1].get("accepted")) is int
        and history[-1]["accepted"] > 0,
        f"missing or inconsistent V5 DAgger training history in {path}",
    )
    require((parent / "model.safetensors").is_file(), f"missing V5 DAgger weights in {parent}")
    norm = parent / DAGGER_STATS
    require(norm.is_file(), f"V5 DAgger parent requires {norm}")
    require(sha256(norm) == src.get("norm_sha256"), "V5 DAgger normalization differs from sources.json")
    return src


def parent_stats(parent):
    src = dagger_sources(parent)
    norm_stats = normalize.load((parent / DAGGER_STATS).parent)
    for key in ("state", "actions"):
        require(key in norm_stats, f"missing V5 DAgger normalization for {key}")
        stats = norm_stats[key]
        require(
            all(np.shape(q) == (7,) and np.isfinite(q).all() for q in (stats.q01, stats.q99))
            and np.all(stats.q99 > stats.q01),
            "invalid parent quantiles",
        )
    return norm_stats, src


def make_loader(config, rank=0, world_size=1, step=0):
    counts, fractions = recipe(config)
    require(config.batch_size == 32 and config.model.action_horizon == HORIZON, "expected batch 32 and 50 actions")
    require(config.data.advantage_conditioned == bool(counts[3]), "unexpected advantage conditioning")
    require(config.pytorch_weight_path, "missing V5 DAgger parent checkpoint")
    parent = Path(config.pytorch_weight_path)
    norm_stats, parent_src = parent_stats(parent)
    cfg = dataclasses.replace(config.data.create(config.assets_dirs, config.model), norm_stats=norm_stats)
    old = yellow.Episodes("train", ["sim", "real"])
    require(0 < old.nsim < len(old), "expected original sim and real demos")
    extra = {}
    provenance = {
        "config": config.name,
        "counts": counts,
        "fractions": fractions,
        "norm_sha256": parent_src["norm_sha256"],
        "demo_manifest_sha256": sha256(yellow.paths()[0] / "manifest.json"),
        "parent_config": parent_src["config"],
        "parent_step": parent_src["end_step"],
        "parent_sources_sha256": sha256(parent / "sources.json"),
        "parent_sha256": sha256(parent / "model.safetensors"),
        "seed": config.seed,
        "indicator_dropout": INDICATOR_DROPOUT,
    }
    if counts[1]:
        root = _root("RECAP_CORRECTIONS")
        extra[1] = corrections(root, provenance["parent_sha256"])
        provenance.update(correction_manifest=sha256(root / "manifest.json"), starts=sha256(root / "starts.csv"))
    if counts[3]:
        labels = _root("RECAP_LABELS")
        extra[3] = rollouts(_root("RECAP_REAL"), labels)
        mix = extra[3].mix
        if mix:
            require(mix.best_hash == provenance["parent_sha256"], "selected DAgger differs from replay parent")
            provenance["source_episodes"] = mix.episodes
            provenance["source_draws"] = mix.cumulative(counts[3] * config.num_train_steps)
        provenance["value_report_sha256"] = sha256(labels / "report.json")
    raw = Windows(old, extra)
    order = Order(raw, counts, config.seed, rank, world_size, step)
    loader = dl.TorchDataLoader(
        Weighted(raw, cfg),
        local_batch_size=32 // world_size,
        sharding=None,
        sampler=order,
        num_workers=config.num_workers,
        seed=config.seed + rank,
        framework="pytorch",
    )
    logging.info("V5 %s windows %s", provenance, {SOURCES[k]: v.count for k, v in extra.items()})

    def batches():
        for b in loader:
            yield Observation.from_dict(b), b["actions"].float(), b["step_weight"], b["source"], b["indicator"]

    return batches(), cfg, provenance


def weighted_rtc(model, observation, actions, weights, sources, fractions):
    """DDP global per-source means, with identical RTC masking for all supervised and conditioned windows."""
    ddp = isinstance(model, torch.nn.parallel.DistributedDataParallel)
    delays = (model.module if ddp else model).sample_rtc_delay(len(actions), actions.device)
    loss = model(observation, actions, delay=delays, return_per_token_loss=True).float().mean(dim=-1)
    valid = torch.arange(actions.shape[1], device=actions.device)[None] >= delays[:, None]
    w = weights.float() * valid / valid.sum(1, keepdim=True).clamp_min(1)
    groups = torch.nn.functional.one_hot(sources.long(), len(SOURCES)).T.float()
    sums = groups @ (w * loss).sum(1)
    mass = groups @ w.sum(1)
    if ddp:
        stats = torch.stack((sums.detach(), mass))
        dist.all_reduce(stats, group=model.process_group)
        sums = stats[0] + dist.get_world_size(model.process_group) * (sums - sums.detach())
        mass = stats[1]
    means = sums / mass.clamp_min(1e-6)
    return means @ means.new_tensor(fractions), means.detach(), mass.detach()
