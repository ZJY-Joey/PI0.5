"""Inspect a real parent or validate one labeled policy batch without training."""

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from openpi.training import config
from openpi.training.recap import real as recap
from openpi.training.recap import require
from openpi.training.recap.real import policy


def check(parent, *, parent_config=None, batch_size=16):
    if parent_config:
        _, info = policy.parent_info(parent, parent_config)
    else:
        cfg = dataclasses.replace(
            config.get_config(recap.CONFIG), pytorch_weight_path=str(parent), batch_size=batch_size, num_workers=0
        )
        batches, _, info, _ = policy.make_loader(cfg)
        observation, actions = next(batches)
        require(
            actions.shape == (batch_size, recap.HORIZON, 32)
            and all(torch.isfinite(t).all() for t in (actions, observation.state)),
            "invalid normalized policy batch",
        )
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--parent-config", help="Check only the named parent, without requiring any recorded data")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    check(**vars(args))
