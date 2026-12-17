"""Validate a V5 DAgger parent or exercise one training batch without starting a policy update."""

import argparse
import dataclasses
import json
from pathlib import Path

import safetensors
import torch

from openpi.training import config
from openpi.training import yellow_v3
from openpi.training.recap import policy
from openpi.training.recap import require


def check_parent(parent):
    _, src = policy.parent_stats(parent)
    with safetensors.safe_open(parent / "model.safetensors", framework="pt") as ckpt:
        keys = set(ckpt.keys())
        modules = [k.removesuffix(".up.weight") for k in keys if k.endswith(".up.weight")]
        require(len(modules) == 235, "unexpected V5 DAgger LoRA adapter count")
        for name in modules:
            require(name + ".down.weight" in keys, f"missing LoRA down projection in {name}")
            up = ckpt.get_slice(name + ".up.weight").get_shape()
            down = ckpt.get_slice(name + ".down.weight").get_shape()
            require(len(up) == len(down) == 2 and up[1] == down[0] == 16, f"unexpected LoRA rank in {name}")
        require(
            "action_out_proj.weight" in keys and ckpt.get_slice("action_out_proj.weight").get_shape() == [32, 1024],
            "unexpected expert shape",
        )
    print(
        f"V5 DAgger parent step {src['end_step']}: {len(modules)} LoRA projections, rank 16, "
        f"stats {parent / policy.DAGGER_STATS}"
    )


def check_batch(cfg):
    loader, data_config, provenance = policy.make_loader(cfg)
    observation, actions, weights, source, indicator = next(loader)
    require(torch.bincount(source, minlength=4).tolist() == list(provenance["counts"]), "bad recipe")
    require(actions.shape == (32, 50, 32) and weights.shape == (32, 50), "bad action or weight shape")
    require(all(torch.isfinite(t).all() for t in (actions, observation.state, weights)), "non-finite batch")
    require((weights >= 0).all() and (indicator[source != 3] == 0).all(), "invalid weights or conditioning")
    for split in ("val", "test"):
        for domain in ("real", "sim"):
            ds, _ = yellow_v3.split_data(data_config, split, domain)
            require(len(ds) > 0, f"empty {domain}/{split}")
    print(json.dumps(provenance, indent=2))
    print("Batch OK. No policy updates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--variant", choices=policy.RECIPES, help="Also check data for this arm")
    args = parser.parse_args()
    check_parent(args.parent)
    if args.variant:
        check_batch(
            dataclasses.replace(
                config.get_config("pi05_ur10e_yellow_v5_" + args.variant),
                pytorch_weight_path=str(args.parent),
                num_workers=0,
            )
        )
