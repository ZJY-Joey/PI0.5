"""Immutable Stage 1 settings and dataset identity."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

PROMPT = "Insert the yellow block into the first slot of the tray."
BASE = {
    "A": "122789d280d8ca83899ff48ce684eac672e42740afb4efd6048e5e297fc2ea55",
    "B": "21c14d44c9c85fd4807b7e91e6cca2b19ce7e04be839e77175837b887347df54",
}
NORM = "d50b6325a2469011cc47efca32cd6c4be5ad233d56599ddf489785b93492d081"
TOKENIZER = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


@dataclass(frozen=True)
class Config:
    embedding_dim: int = 2048
    encoder_layers: int = 2
    decoder_layers: int = 2
    heads: int = 8
    dim_feedforward: int = 8192
    lr: float = 1e-4
    weight_decay: float = 1e-5
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    batch_size: int = 32
    vla_finetune_alpha: float = 0.0
    num_train_steps: int = 5000
    save_every: int = 1000
    image_only: bool = True
    valid_image_tokens: int = 512
    seed: int = 42


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def bases(route, root):
    weights = Path(root) / "model.safetensors"
    (norm,) = Path(root).glob("assets/*/train/norm_stats.json")
    check(weights, BASE[route])
    check(norm, NORM)
    return weights, norm


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def split(root):
    root = Path(root)
    blocked = set(read(root / "blocked76.json")["episodes"])
    if len(blocked) != 76 or read(root / "config.json")["excluded76_intersection"] != 0:
        raise ValueError("invalid source")
    rng = random.Random(Config.seed)
    result = []
    seen = set()
    offset = 0
    for day, plan, n, length, v in [("1222", "plan1222", 124, 60649, 11), ("1223", "plan", 96, 40351, 9)]:
        folder = Path("datasets/ur10e_yellow_block_slot_20261210") / ("teleop" + day)
        rows = read(root / (plan + ".json"))["episodes"]
        meta = (root / folder / "meta/episodes.jsonl").read_text().splitlines()
        held = set(rng.sample(range(n), v))
        if len(rows) != n or sum(e["length"] for e in rows) != length:
            raise ValueError(day)
        for i, (e, line) in enumerate(zip(rows, meta, strict=True)):
            m = json.loads(line)
            if (
                m["episode_index"] != i
                or e["index"] != i
                or e["length"] != m["length"]
                or m["tasks"] != [PROMPT]
                or e["name"] in seen
                or e["name"] in blocked
            ):
                raise ValueError(e)
            seen.add(e["name"])
            result.append(
                {
                    "day": day,
                    "name": e["name"],
                    "index": i,
                    "start": offset,
                    "length": m["length"],
                    "val": i in held,
                    "path": str(folder / f"data/chunk-000/episode_{i:06}.parquet"),
                }
            )
            offset += m["length"]
    return {"seed": Config.seed, "frames": offset, "excluded76_intersection": len(seen & blocked), "episodes": result}
