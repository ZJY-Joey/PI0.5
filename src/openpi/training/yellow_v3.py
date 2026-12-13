"""Episode-disjoint V3 cache. All coordinates in UR base. Only complete 50-step windows."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from openpi.models.model import Observation
from openpi.training import data_loader as dl


def paths():
    return Path(os.environ["YELLOW_ROOT"]), Path(os.environ["YELLOW_CACHE"])


def metadata():
    return json.loads((paths()[0] / "manifest.json").read_text())


class Episodes:
    """Index all complete 50-frame windows, leaving the 49-frame tail in the backing arrays."""

    def __init__(self, split, domains):
        self.prompt = "Insert the yellow block into the first slot of the tray."
        self.episodes = []
        self.nsim = 0
        self.paths = []
        self.starts = []
        cache = paths()[1]
        data = []
        cursor = 0
        records = metadata()
        for domain in domains:
            for row in records:
                if row["split"] != split or row["kind"] != domain:
                    continue
                file = cache / row["name"]
                with np.load(file.with_suffix(".npz")) as arrays:
                    a = np.column_stack([arrays[k] for k in ("state", "actions", "weights")])
                length = row["length"]
                assert a.shape == (length, 15)
                # For training/validation the index is into the compact array of valid starts.
                self.episodes.append({"length": length, "global_start": cursor, "domain": domain})
                self.paths.append(file.with_suffix(".npy"))
                self.starts.append(cursor)
                data.append(a)
                cursor += length - 49
            if domain == "sim":
                self.nsim = cursor
        self.data = np.vstack(data)
        self.starts = np.array(self.starts)
        self.n = cursor
        assert len(self.data) == cursor + 49 * len(data)

    def __len__(self):
        return self.n

    def locate(self, i):
        ep = int(np.searchsorted(self.starts, i, side="right")) - 1
        return ep, int(i - self.starts[ep]), int(i + 49 * ep)

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        ep, f, j = self.locate(i)
        pair = np.zeros((2, 224, 224, 3), np.uint8)
        pair[:, 28:196] = np.load(self.paths[ep], mmap_mode="r")[f]
        return {
            "image": pair[0],
            "wrist_image": pair[1],
            "state": self.data[j, :7].copy(),
            "actions": self.data[j : j + 50, 7:14].copy(),
            "prompt": self.prompt,
        }


class Weighted:
    def __init__(self, raw, cfg):
        self.raw = raw
        self.transformed = dl.transform_dataset(raw, cfg, training=True)

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        item = self.transformed[i]
        j = self.raw.locate(i)[2]
        return {**item, "step_weight": self.raw.data[j : j + 50, 14].copy()}


class BatchOrder(torch.utils.data.Sampler):
    """Shuffle simulation without replacement and append real draws to each complete batch."""

    def __init__(self, raw, size, seed, mix):
        self.rng = np.random.default_rng(seed)
        self.ns = raw.nsim
        self.n = len(raw)
        self.real = size // 4 if mix else 0
        self.sim = size - self.real

    def __len__(self):
        return (self.ns // self.sim) * (self.sim + self.real)

    def __iter__(self):
        sim = self.rng.permutation(self.ns)
        for start in range(0, self.ns - self.sim + 1, self.sim):
            yield from sim[start : start + self.sim].tolist()
            if self.real:
                yield from self.rng.integers(self.ns, self.n, size=self.real).tolist()


def make_loader(config):
    cfg = config.data.create(config.assets_dirs, config.model)
    mixed = "_mix/" in cfg.repo_id
    raw = Episodes("train", ["sim", "real"] if mixed else ["sim"])
    assert config.model.action_horizon == 50
    assert config.batch_size == 32
    ds = Weighted(raw, cfg)
    order = BatchOrder(raw, config.batch_size, config.seed, mixed)
    batches = dl.TorchDataLoader(
        ds,
        local_batch_size=config.batch_size,
        sharding=None,
        shuffle=False,
        sampler=order,
        num_workers=config.num_workers,
        seed=config.seed,
        framework="pytorch",
    )

    def iterator():
        for b in batches:
            yield Observation.from_dict(b), b["actions"], b["step_weight"]

    return iterator(), cfg


def split_data(cfg, split, domain):
    raw = Episodes(split, [domain])
    return dl.transform_dataset(raw, cfg), raw.episodes


def weighted_rtc(model, observation, actions, weight, mixed):
    # Use the unchanged RTC sampler, including its zero-delay probability.
    delay = model.sample_rtc_delay(len(actions), actions.device)
    losses = model(observation, actions, delay=delay, return_per_token_loss=True).mean(dim=-1)
    valid = torch.arange(actions.shape[1], device=actions.device)[None, :] >= delay[:, None]

    def reduce(err, w, v):
        # Each window contributes in proportion to its mean quality, irrespective of prefix length.
        w = w * v / v.sum(dim=1, keepdim=True).clamp_min(1)
        return (err * w).sum() / w.sum().clamp_min(1e-6)

    if not mixed:
        return reduce(losses, weight, valid)
    cut = len(actions) * 3 // 4
    return 0.75 * reduce(losses[:cut], weight[:cut], valid[:cut]) + 0.25 * reduce(
        losses[cut:], weight[cut:], valid[cut:]
    )
