"""Real-only RECAP replay for the UR10e yellow-block policy. No simulator or DAgger pool."""

from collections import defaultdict
import dataclasses
import json
import logging
import os
from pathlib import Path
import re

import numpy as np
import safetensors
import torch

from openpi.models.model import Observation
from openpi.shared import normalize
from openpi.training import data_loader
from openpi.training.recap import HORIZON
from openpi.training.recap import PROMPT
from openpi.training.recap import read_json
from openpi.training.recap import real as recap
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap.real import verify_rollout
from openpi.training.recap.real.corrections import manual_exclusions
from openpi.training.recap.real.prepare import check_split
from openpi.training.recap.real.review import LABEL_RULE
from openpi.training.recap.real.review import exclusion
from openpi.training.recap.real.review import verify_review
from openpi.training.recap.real.value import MODEL_ID
from openpi.training.recap.real.value import SIGLIP_ID
from openpi.training.recap.real.value import TARGET_RULE

INDICATOR_DROPOUT = 0.30


def parent_info(parent, name):
    """Identify the normalization by the actual recording config, never by a directory nickname."""
    require(recap.real_policy(name), f"unsupported real parent {name}")
    dataset = "ur10e_yellow_block_slot_20261210"
    if name == recap.CONFIG:
        asset = recap.ASSET
    elif "_rtc_full76_" in name:
        asset = dataset + "_rtc_full76/train"
    elif "_rtc_52_12_12_" in name:
        asset = dataset + "_rtc_52_12_12/train"
    elif name == "pi05_ur10e_yellow_block_slot1_vlm_lora":
        asset = dataset + "_all/train"
    else:
        asset = dataset + "/train"
    path = parent / "assets" / asset / "norm_stats.json"
    stats = normalize.load(path.parent)
    for key in ("state", "actions"):
        item = stats[key]
        require(
            all(np.shape(v) == (7,) and np.isfinite(v).all() for v in (item.q01, item.q99))
            and np.all(item.q99 > item.q01),
            f"invalid {key} quantiles",
        )
    model = parent / "model.safetensors"
    with safetensors.safe_open(model, framework="pt") as ckpt:
        keys = set(ckpt.keys())
        require(
            "action_out_proj.weight" in keys and ckpt.get_slice("action_out_proj.weight").get_shape()[0] == 32,
            "missing pi0.5 action projection",
        )
        adapters = [k.removesuffix(".up.weight") for k in keys if k.endswith(".up.weight")]
        require(bool(adapters) == (name == recap.CONFIG or "vlm_lora" in name), "parent adapter type mismatch")
        for module in adapters:
            require(
                ckpt.get_slice(module + ".up.weight").get_shape()[1] == 16
                and ckpt.get_slice(module + ".down.weight").get_shape()[0] == 16,
                "expected rank 16 LoRA",
            )
    return stats, {
        "parent_config": name,
        "parent_sha256": sha256(model),
        "norm_sha256": sha256(path),
        "parent_asset": asset,
        "parent_has_lora": bool(adapters),
        "adapter_count": len(adapters),
    }


def images_at(path, t):
    pair = np.zeros((2, 224, 224, 3), np.uint8)
    pair[:, 28:196] = np.load(path, mmap_mode="r")[t]
    return pair


class Episodes:
    """Retain paths instead of mapping all videos into each data-loader subprocess."""

    def __init__(self):
        self.data = []
        self.choices = []
        self.count = 0

    def add(self, path, length, choices):
        if not choices:
            return
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            state, actions = z["state"], z["actions"]
        require(
            state.shape == actions.shape == (length, 7) and np.isfinite(state).all() and np.isfinite(actions).all(),
            f"bad states or actions at {path}",
        )
        image = path.with_suffix(".npy")
        im = np.load(image, mmap_mode="r")
        require(im.dtype == np.uint8 and im.shape == (length, 2, 168, 224, 3), f"bad camera pair at {path}")
        self.data.append((state, actions, image))
        self.choices.append(choices)
        self.count += len(choices)

    def draw(self, rng):
        ep = int(rng.integers(len(self.data)))
        choices = self.choices[ep]
        start, label = choices[int(rng.integers(len(choices)))]
        return ep, start, label

    def sample(self, ep, t, label):
        states, actions, file = self.data[ep]
        pair = images_at(file, t)
        return {
            "image": pair[0],
            "wrist_image": pair[1],
            "state": states[t].copy(),
            "actions": actions[t : t + HORIZON].copy(),
            "prompt": PROMPT,
            "advantage": label,
        }


def demos(root):
    """Optional replay of the cached original real training split only."""
    pool = Episodes()
    rows = [r for r in read_json(root / "manifest.json") if r["kind"] == "real" and r["split"] == "train"]
    require(rows and len({r["name"] for r in rows}) == len(rows), "no unique real training demos")
    for r in rows:
        require(re.fullmatch(r"real_train_[0-9]+", r["name"]), "expected a real train cache")
        choices = [(i, 0) for i in range(r["length"] - HORIZON + 1)]
        pool.add(root / "frames" / r["name"], r["length"], choices)
    require(pool.count, "no complete demo windows")
    return pool


def read_windows(labels, root, rows):
    report = read_json(labels / "report.json")
    path = labels / "windows.jsonl"
    require(
        report["schema"] == 1
        and report["value_model"] in (MODEL_ID, SIGLIP_ID)
        and report.get("target_rule") == TARGET_RULE
        and report["horizon"] == HORIZON
        and report["limit"] == rows[0]["limit"]
        and report["label_rule"] == LABEL_RULE
        and report["manifest_sha256"] == sha256(root / "manifest.json")
        and report["windows_sha256"] == sha256(path),
        "stale or mismatched RECAP labels",
    )
    require(0 < report["autonomous_positive"] < report["autonomous_windows"], "collapsed autonomous labels")
    by_name = {r["name"]: r for r in rows if r["split"] == "train"}
    manual_drops = {name: manual_exclusions(root, r) for name, r in by_name.items()}
    starts = defaultdict(dict)
    with path.open() as stream:
        for line in stream:
            w = json.loads(line)
            name, i = w["name"], w["start"]
            require(name in by_name and type(i) is int and i not in starts[name], "invalid or held-out window")
            r = by_name[name]
            require(0 <= i <= r["length"] - HORIZON, "window outside episode")
            require(type(w["human"]) is bool and type(w["positive"]) is bool, "missing binary label")
            reason = exclusion(r, i, w["human"], manual_drops=manual_drops[name])
            require(reason is None, f"{name} start {i}: excluded by {reason}")
            if w["human"]:
                require(r["corrections_approved"] and w["positive"] and w["advantage"] is None, "unapproved correction")
            else:
                require(
                    np.isfinite(w["advantage"]) and w["positive"] == (w["advantage"] > report["threshold"]),
                    "inconsistent advantage",
                )
            starts[name][i] = w
    return starts, report


def pools(root, labels, rows):
    starts, report = read_windows(labels, root, rows)
    train, val = Episodes(), Episodes()
    for r in rows:
        name = r["name"]
        verify_rollout(root / "cache", r)
        path = root / "cache" / name
        with np.load(path.with_suffix(".npz")) as z:
            human = z["human"]
        require(human.dtype == bool and human.shape == (r["length"],), "missing control sources")
        verify_review(r, human)
        if r["split"] == "val":
            if r["success"]:
                require(not human.any(), "assisted evaluation cannot count as autonomous")
                val.add(
                    path,
                    r["length"],
                    [(i, 1) for i in range(r["length"] - HORIZON + 1) if exclusion(r, i, manual=False) is None],
                )
            continue
        choices = []
        for t, w in starts[name].items():
            require(np.all(human[t : t + HORIZON] == w["human"]), f"{name}: mixed control sources")
            choices.append((t, 1 if w["positive"] else -1))
        train.add(path, r["length"], choices)
    require(train.count == report["autonomous_windows"] + report["manual_windows"] > 0, "label count mismatch")
    return train, val


class Windows:
    def __init__(self, rollouts, demonstrations=None):
        self.pools = [rollouts] + ([demonstrations] if demonstrations is not None else [])

    def __len__(self):
        return sum(p.count for p in self.pools)

    def __getitem__(self, key):
        source, ep, t, label = key
        return self.pools[source].sample(ep, t, label)


class Order(torch.utils.data.Sampler):
    """One deterministic sequence per global update, sharded identically on all ranks."""

    def __init__(self, raw, batch, seed, step, rank, world):
        require(0 <= rank < world and batch > 0 and batch % world == 0, "batch must be divisible by world size")
        self.raw, self.batch, self.seed, self.step = raw, batch, seed, step
        self.rank, self.world = rank, world
        self.n_demo = batch // 4 if len(raw.pools) > 1 else 0
        require(len(raw.pools) == 1 or self.n_demo > 0, "demo replay requires batch >= 4")

    def __iter__(self):
        while True:
            rng = np.random.default_rng([self.seed, self.step])
            batch = []
            for i in range(self.batch):
                src = int(i < self.n_demo)
                ep, t, label = self.raw.pools[src].draw(rng)
                if label and rng.random() < INDICATOR_DROPOUT:
                    label = 0
                batch.append((src, ep, t, label))
            rng.shuffle(batch)
            self.step += 1
            yield from batch[self.rank :: self.world]


class Validation:
    """Teacher-forced positive condition only on autonomous successes in the placement holdout."""

    def __init__(self, pool):
        self.pool = pool
        self.keys = [(ep, t, label) for ep, choices in enumerate(pool.choices) for t, label in choices]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return self.pool.sample(*self.keys[i])


def make_loader(cfg, *, rank=0, world=1, step=0):
    require(
        cfg.name == recap.CONFIG
        and cfg.data.advantage_conditioned
        and cfg.model.action_horizon == HORIZON
        and cfg.model.action_loss_dim == 7
        and cfg.model.rtc_training_max_delay > 0,
        "incorrect real RECAP config",
    )
    require(cfg.pytorch_weight_path, "provide the collection checkpoint")
    require(os.getenv("RECAP_REAL") and os.getenv("RECAP_LABELS"), "set RECAP_REAL and RECAP_LABELS")
    root, labels = Path(os.environ["RECAP_REAL"]), Path(os.environ["RECAP_LABELS"])
    rows = read_json(root / "manifest.json")
    check_split(rows)
    stats, info = parent_info(Path(cfg.pytorch_weight_path), rows[0]["model_id"])
    require(
        info["parent_sha256"] == rows[0]["model_sha256"] and info["norm_sha256"] == rows[0]["norm_stats_sha256"],
        "collection model or normalization differs from parent",
    )
    train, val = pools(root, labels, rows)
    demo = None
    if os.getenv("RECAP_DEMOS"):
        directory = Path(os.environ["RECAP_DEMOS"])
        demo = demos(directory)
        info["demo_manifest_sha256"] = sha256(directory / "manifest.json")
        info["demo_count"] = len(demo.data)
    dc = dataclasses.replace(cfg.data.create(cfg.assets_dirs, cfg.model), norm_stats=stats)
    raw = Windows(train, demo)
    order = Order(raw, cfg.batch_size, cfg.seed, step, rank, world)
    info.update(
        config=cfg.name,
        learning_rate=dataclasses.asdict(cfg.lr_schedule),
        lora=dataclasses.asdict(cfg.pytorch_vlm_lora),
        rtc_max_delay=cfg.model.rtc_training_max_delay,
        rtc_zero_delay=cfg.model.rtc_training_zero_delay_prob,
        seed=cfg.seed,
        batch_size=cfg.batch_size,
        n_demo=order.n_demo,
        indicator_dropout=INDICATOR_DROPOUT,
        manifest_sha256=sha256(root / "manifest.json"),
        report_sha256=sha256(labels / "report.json"),
        train_windows=train.count,
        val_success_windows=val.count,
    )
    require(len(raw) >= cfg.batch_size // world, "too few training windows for the selected batch")
    loader = data_loader.TorchDataLoader(
        data_loader.transform_dataset(raw, dc, training=True),
        local_batch_size=cfg.batch_size // world,
        sharding=None,
        sampler=order,
        num_workers=cfg.num_workers,
        seed=cfg.seed + rank,
        framework="pytorch",
    )
    logging.info("Real RECAP sources %s", info)

    def batches():
        for b in loader:
            yield Observation.from_dict(b), b["actions"].float()

    return batches(), dc, info, data_loader.transform_dataset(Validation(val), dc)
