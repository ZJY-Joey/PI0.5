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
    """Shuffle simulation without replacement, append real draws, and shard cleanly across DDP ranks."""

    def __init__(self, raw, size, seed, mix, real_count=None, rank=0, world_size=1):
        self.rng = np.random.default_rng(seed)
        self.ns = raw.nsim
        self.n = len(raw)
        self.rank = int(rank)
        self.world_size = int(world_size)
        if not mix:
            self.real = 0
        elif real_count is not None:
            self.real = int(real_count)
        else:
            self.real = size // 4
        self.sim = size - self.real
        assert size % self.world_size == 0, f"global batch {size} not divisible by world_size {self.world_size}"
        assert 0 <= self.rank < self.world_size
        assert 0 < self.sim <= self.ns
        self.local_size = size // self.world_size

    def __len__(self):
        return (self.ns // self.sim) * self.local_size

    def __iter__(self):
        sim = self.rng.permutation(self.ns)
        for start in range(0, self.ns - self.sim + 1, self.sim):
            batch = sim[start : start + self.sim]
            if self.real:
                real_draws = self.rng.integers(self.ns, self.n, size=self.real)
                batch = np.concatenate((batch, real_draws))
            # Every rank uses the same RNG stream. A 29:3 batch shards into 15:1 and 14:2.
            yield from batch[self.rank :: self.world_size].tolist()


def local_real_count(size, real_count, rank, world_size):
    return size // world_size - len(range(rank, size - real_count, world_size))


def mix_spec(config):
    """Return (mixed, global_real_count, real_weight) for yellow V3/V4 configs."""
    is_v4 = config.name.startswith("pi05_ur10e_yellow_v4_")
    mixed = config.name.endswith(("_mix", "_ft"))
    if not mixed:
        return False, 0, 0.0
    if is_v4:
        return True, 3, 0.10
    return True, config.batch_size // 4, 0.25


def make_loader(config, rank=0, world_size=1):
    cfg = config.data.create(config.assets_dirs, config.model)
    mixed, real_count, _real_weight = mix_spec(config)
    raw = Episodes("train", ["sim", "real"] if mixed else ["sim"])
    assert config.model.action_horizon == 50
    assert config.batch_size == 32
    assert config.batch_size % world_size == 0
    ds = Weighted(raw, cfg)
    order = BatchOrder(
        raw, config.batch_size, config.seed, mixed, real_count=real_count, rank=rank, world_size=world_size
    )
    batches = dl.TorchDataLoader(
        ds,
        local_batch_size=config.batch_size // world_size,
        sharding=None,
        shuffle=False,
        sampler=order,
        num_workers=config.num_workers,
        seed=config.seed + rank,
        framework="pytorch",
    )

    def iterator():
        for b in batches:
            yield Observation.from_dict(b), b["actions"], b["step_weight"]

    return iterator(), cfg


def split_data(cfg, split, domain):
    raw = Episodes(split, [domain])
    return dl.transform_dataset(raw, cfg), raw.episodes


def weighted_rtc(model, observation, actions, weight, mixed, *, real_count=None, real_weight=0.25):
    # Use the unchanged RTC sampler, including its zero-delay probability (supports DDP wrapper).
    raw_model = model.module if hasattr(model, "module") else model
    delay = raw_model.sample_rtc_delay(len(actions), actions.device)
    losses = model(observation, actions, delay=delay, return_per_token_loss=True).mean(dim=-1)
    valid = torch.arange(actions.shape[1], device=actions.device)[None, :] >= delay[:, None]

    # Preserve the global quality-weighted objective even when a rank has no valid
    # real frames. Averaging per-rank means would give the 1 and 2 real draws equal mass.
    w = weight * valid / valid.sum(dim=1, keepdim=True).clamp_min(1)
    cut = len(actions) - (len(actions) // 4 if real_count is None else int(real_count))
    domains = (slice(None, cut), slice(cut, None)) if mixed else (slice(None),)
    sums = torch.stack([(losses[s] * w[s]).sum() for s in domains])
    mass = torch.stack([w[s].sum() for s in domains])
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        stats = torch.stack((sums.detach(), mass))
        torch.distributed.all_reduce(stats, group=model.process_group)
        # Report the global value on both ranks. DDP averages parameter gradients.
        world = torch.distributed.get_world_size(model.process_group)
        sums = stats[0] + world * (sums - sums.detach())
        mass = stats[1]
    means = sums / mass.clamp_min(1e-6)
    return (1 - real_weight) * means[0] + real_weight * means[1] if mixed else means[0]
