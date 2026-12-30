"""Single source of frozen global frame indices, shared by CPU audit, Value and Policy."""

import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

R = Path(os.environ.get("RUN_DIR", ".")).resolve()
rank = int(os.getenv("LOCAL_RANK", "0"))
world = int(os.getenv("WORLD_SIZE", "1"))
MODEL = "122789d280d8ca83899ff48ce684eac672e42740afb4efd6048e5e297fc2ea55"
NORM = "d50b6325a2469011cc47efca32cd6c4be5ad233d56599ddf489785b93492d081"
ASSET = "ur10e_yellow_block_slot_20261210_rtc_full76/train"
CONFIG = "pi05_ur10e_yellow_block_slot1_rtc_full76_vlm_lora_from_base"
STEPS = (100, 250, 500)
HORIZON = 50


def read(p):
    return json.loads(Path(p).read_bytes())


def dump(p, obj):
    p = Path(p)
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def start():
    import torch
    import torch.distributed as dist

    if (
        not __debug__
        or os.getenv("VIEW220_PHASE") != "2"
        or world != 1
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-7e53a46d-a145-b256-17b4-c46f45889d65"
    ):
        raise RuntimeError("use guarded phase 2 launcher on 3090 GPU 3")
    torch.cuda.set_device(rank)
    torch.manual_seed(42)
    np.random.seed(42)
    dist.init_process_group("nccl")
    log(device=torch.cuda.get_device_name(rank))


def log(**kw):
    if rank == 0:
        print(json.dumps(dict(time=time.strftime("%FT%T"), **kw), allow_nan=False), flush=True)


def own(row):
    return row["kind"] == "rollout" and (row["model_sha256"], row["norm_sha256"]) == (MODEL, NORM)


def masks(row):
    n = row["frames"]
    assert n >= HORIZON and row["split"] in ("train", "val")
    demo = row["kind"] == "sft"
    gate = np.zeros(n, bool)
    if row["policy"]:
        assert row["split"] == "train" and (demo or own(row))
        assert not row["assisted"] and row["interventions"] == 0
        end = row.get("failure_at")
        gate[: max(0, (n if end is None else end) - HORIZON + 1)] = True
        assert gate.any()
    terminal = 0 if row["success"] or row["assisted"] else -300
    returns = np.arange(terminal + 1 - n, terminal + 1, dtype=np.int32)
    assert returns.min() >= -2099 and row["terminal"] == returns[-1]
    return dict(
        gate=gate,
        threshold=gate & (not demo),
        label=np.full(n, bool(row["policy"] and not demo)),
        train=np.full(n, row["split"] == "train"),
        demo=np.full(n, demo),
        returns=returns,
        assist=np.full(n, bool(row["interventions"])),
        primary=np.full(n, row["validation"] == "session"),
    )


def draws(ok, demo, steps, batch):
    rng = np.random.default_rng(42)
    pairs = []
    for mask in (demo, ~demo):
        choices = np.flatnonzero(ok & mask)
        n = steps * batch // 2
        assert len(choices)
        pairs.append(np.concatenate([rng.permutation(choices) for _ in range(1 + n // len(choices))])[:n])
    return np.stack(pairs, axis=-1).reshape(steps, batch)


def td(data, ids, v):
    assert np.array_equal(ids, np.flatnonzero(data.label))
    err = data.y[ids] - v
    assert err.shape == ids.shape and np.isfinite(err).all()
    adv = err.copy()
    same = data.ep[ids[:-10]] == data.ep[ids[10:]]
    adv[:-10] -= err[10:] * same
    return adv


def weights(data, ids, pos):
    w = np.full(len(data.y), np.nan, np.float32)
    w[data.gate & data.demo] = 1.0
    valid = data.threshold[ids]
    w[ids[valid]] = np.where(pos[valid], 2.0, 0.25)
    assert np.array_equal(np.isfinite(w), data.gate)
    return w


class Data:
    def __init__(self, base=None, *, images=True):
        root = Path(base) if base else R
        if not __debug__:
            raise RuntimeError("assertions required")
        self.root = root
        self.meta = read(root / "audit.json")
        b = root / "bundle"
        assert self.meta["manifest"] == sha(b / "manifest.json")
        m = read(b / "manifest.json")
        assert m["return_range"] == [-2099, 0] and m["settings"] == SETTINGS
        assert sha(b / "selection.jsonl") == m["selection_sha256"]
        self.rows = list(map(json.loads, (b / "selection.jsonl").read_text().splitlines()))
        assert len(self.rows) == len(set(r["id"] for r in self.rows)) == m["episodes"]
        self.begin = np.cumsum([0] + [r["frames"] for r in self.rows])[:-1]
        flat = {}
        self.im = []
        for key, row in enumerate(self.rows):
            n = row["frames"]
            p = b / "arrays" / (row["id"] + ".npz")
            assert sha(p) == row["arrays_sha256"]
            with np.load(p, allow_pickle=False) as z:
                a = {k: z[k] for k in ("state", "actions", "human")}
            assert hashlib.sha256(np.hstack((a["state"], a["actions"]))).hexdigest() == row["sa_sha256"]
            assert a["state"].shape == a["actions"].shape == (n, 7) and np.isfinite([a["state"], a["actions"]]).all()
            a.update(masks(row), ep=np.full(n, key))
            if row["policy"]:
                assert np.all(a["human"] == a["demo"])
            for k, v in a.items():
                flat.setdefault(k, []).append(v)
            if images:
                file = root / "frames" / (row["id"] + ".npy")
                assert sha(file) == row["images_sha256"], file
                rgb = np.load(file, mmap_mode="r")
                assert rgb.shape == (n, 2, 168, 224, 3) and rgb.dtype == np.uint8
                self.im.append(rgb)
        for k, v in flat.items():
            setattr(self, k, np.concatenate(v))
        self.y = self.returns.astype("float32") / 2099
        assert not (self.train & self.primary).any() and self.primary.any()
        assert np.array_equal(self.label & self.gate, self.threshold)
        for name, expected in [
            ("value", self.train),
            ("policy", self.gate),
            ("label", self.label),
            ("threshold", self.threshold),
            ("holdout", ~self.train),
        ]:
            path = b / (name + ".npy")
            assert sha(path) == m["files"][path.name]
            assert np.array_equal(np.load(path), np.flatnonzero(expected))
        self.manifest = m

    def pixels(self, ids):
        return np.stack([self.im[self.ep[i]][i - self.begin[self.ep[i]]] for i in ids])

    def sample(self, steps, batch, policy):
        file = "policy_draws.npy" if policy else "value_draws.npy"
        p = self.root / "bundle" / file
        assert sha(p) == self.manifest["files"][file]
        ids = np.load(p)
        assert ids.shape == (steps, batch) and self.train[ids].all()
        assert not policy or self.gate[ids].all()
        assert np.all(self.demo[ids].sum(1) == batch // 2)
        return ids.reshape(steps, world, batch // world)


SETTINGS = read(Path(__file__).with_name("training_settings.json"))
assert (
    SETTINGS["seed"] == 42 and SETTINGS["policy_steps"] == STEPS[-1] and tuple(SETTINGS["policy_checkpoints"]) == STEPS
)
