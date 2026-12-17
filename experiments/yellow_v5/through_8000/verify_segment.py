"""Post-save verification on MYK CPU. No model inference, GPU or optimizer update."""

import json
import math
import os
import sys

from cadence import before
from correction_windows import LR_FLOOR
from correction_windows import SPLIT_FROM
from correction_windows import revision_plan
from safetensors import safe_open
from shared import CFG
from shared import CKPTS
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import validate_checkpoint
from shared import write
import torch


def finite(tensor):
    return all(bool(torch.isfinite(part).all()) for part in tensor.reshape(-1).split(4_000_000))


def main(step):
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "verification must use CPU")
    parent = before(step)
    p = checkpoint(step)
    proof = validate_checkpoint(step)
    parent_proof = read(ROOT / str(parent) / "checkpoint.json")
    s = read(p / "sources.json")
    require(
        s["start_step"] == parent
        and s["end_step"] == step
        and s["world_size"] == 4
        and s["counts"] == [23, 6, 3, 0]
        and s["fractions"] == [0.7, 0.2, 0.1, 0]
        and s["corrections"] == read(ROOT / str(parent) / "chain.json")
        and s["parent_sha256"] == parent_proof["sha256"]["model.safetensors"]
        and s["optimizer_sha256"] == parent_proof["sha256"]["optimizer.pt"],
        "checkpoint lineage",
    )
    meta = torch.load(p / "metadata.pt", map_location="cpu", weights_only=False)
    require(meta["global_step"] == step and meta["config"]["name"] == CFG, "incorrect metadata")
    with (
        safe_open(p / "model.safetensors", framework="pt", device="cpu") as cur,
        safe_open(checkpoint(parent) / "model.safetensors", framework="pt", device="cpu") as prev,
    ):
        keys = cur.keys()
        require(keys == prev.keys(), "model key mismatch")
        changed = 0
        for k in keys:
            require(
                cur.get_slice(k).get_shape() == prev.get_slice(k).get_shape() and finite(cur.get_tensor(k)),
                "bad tensor " + k,
            )
            if k.endswith(".up.weight") and not torch.equal(cur.get_tensor(k), prev.get_tensor(k)):
                changed += 1
        require(
            changed > 0
            and not torch.equal(cur.get_tensor("action_out_proj.weight"), prev.get_tensor("action_out_proj.weight")),
            "model unchanged",
        )
    opt = torch.load(p / "optimizer.pt", map_location="cpu", weights_only=False, mmap=True)
    states = opt["state"]
    require(
        len(states) == 670 and [len(g["params"]) for g in opt["param_groups"]] == [208, 470], "AdamW group mismatch"
    )
    for v in states.values():
        require(int(v["step"]) == step and finite(v["exp_avg"]) and finite(v["exp_avg_sq"]), "invalid optimizer state")
    if parent >= SPLIT_FROM:
        require(
            s.get("revision_plan") == revision_plan(parent, s["corrections"])
            and s["lr"] == meta["config"]["lr_schedule"]
            and s["lr"]["peak_lr"] == s["lr"]["decay_lr"] == LR_FLOOR
            and meta["config"]["pytorch_vlm_lora"]["peak_lr"] == LR_FLOOR
            and all(g["lr"] == LR_FLOOR for g in opt["param_groups"]),
            "correction split or learning rate drift",
        )
    rows = [json.loads(x) for x in (CKPTS / "validation.jsonl").read_text().splitlines()]
    val = next(x for x in reversed(rows) if x["step"] == step)
    require(
        all(
            math.isfinite(val[k])
            for k in ("val_loss_rtc", "sim_val_loss_rtc", "val_pos_rmse_rtc_mm", "sim_val_pos_rmse_rtc_mm")
        ),
        "validation error",
    )
    result = {
        "checkpoint": str(p),
        "global_step": step,
        "start_step": parent,
        "actual_updates": step - parent,
        "optimizer_states": len(states),
        "model_tensors": len(keys),
        "changed_lora_projections": changed,
        "action_output_changed": True,
        "model_and_moments_finite": True,
        "lr": opt["param_groups"][0]["lr"],
        "sha256": proof["sha256"],
        "bytes": sum((p / f).stat().st_size for f in proof["sha256"]),
        "validation": val,
        "trained_scenes": sum(x["accepted"] for x in s["corrections"]),
        "extra_branches": sum(x["extra"] for x in s["recovery_pools"]),
        "window_sampler": s["window_sampler"],
    }
    if parent >= SPLIT_FROM:
        result["revision_plan"] = s["revision_plan"]
    write(RUN / "reports" / f"verified-checkpoint-{step}.json", result)
    print(result)


if __name__ == "__main__":
    main(int(sys.argv[1]))
