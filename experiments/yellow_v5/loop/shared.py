"""Paths and immutable inputs for the Mix-4k continuous experiment."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from cadence import PAUSED
from cadence import STEPS

RUN = Path(os.environ["RUN"])
M4 = Path(os.environ["M4"])
BASE = "pi05_ur10e_yellow_v4_mix"
CFG = "pi05_ur10e_yellow_v5_sim"
EXP = "v5_base"
CKPTS = RUN / "checkpoints" / CFG / EXP
ROOT = RUN / "rounds"
MIN_CORRECTIONS, N_V, N_H = 100, 16, 20


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def checkpoint(step):
    require(step in STEPS, "bad checkpoint step")
    return M4 if step == 4000 else CKPTS / str(step)


def split_cases(step, group):
    # Only D episodes can train. V and H use fixed paired placements and noise.
    if group == "D":
        plan = read(ROOT / str(step) / "plan.json")
        require(plan["step"] == step and plan["target"] == MIN_CORRECTIONS, "wrong quota plan")
        return [(j, 0) for j in range(plan["first"], plan["last"] + 1)]
    return [(i, 0) for i in range(1, 1 + {"V": N_V, "H": N_H}[group])]


def model_hash(step):
    proof = read(RUN / "m4.json") if step == 4000 else read(ROOT / str(step) / "checkpoint.json")
    return proof["sha256"]["model.safetensors"]


def validate_checkpoint(step):
    ckpt = checkpoint(step)
    ref = read(RUN / "m4.json")
    norm = "assets/" + ("yellow_v4_mix" if step == 4000 else "yellow_v5") + "/train/norm_stats.json"
    files = ["model.safetensors", "metadata.pt", "optimizer.pt", norm]
    if step != 4000:
        files.append("sources.json")
    proof = {"source": str(ckpt), "sha256": {k: digest(ckpt / k) for k in files}}
    require(proof["sha256"][norm] == ref["sha256"]["assets/yellow_v4_mix/train/norm_stats.json"], "norm changed")
    if step == 4000:
        require(proof == ref, "Mix 4k checksum mismatch")
    if step == PAUSED:
        saved = read(RUN / "checkpoint_now/verified.json")
        require(
            saved["global_step"] == step and saved["checkpoint"] == str(ckpt) and saved["sha256"] == proof["sha256"],
            "manual checkpoint changed",
        )
    out = ROOT / str(step) / "checkpoint.json"
    if out.exists():
        require(read(out) == proof, "changed checkpoint after registration")
    else:
        write(out, proof)
    return proof
