"""One new 1,000-update run from the selected V5 DAgger policy on PPU 4-7."""

import dataclasses
import os
from pathlib import Path
import sys

from rollouts import BASE
from rollouts import POLICY
from shared import read
from shared import require
import torch

from openpi.training import config
from scripts import train_pytorch


def configuration(folder, parent, *, resume=False):
    source = config.get_config(POLICY)
    cfg = dataclasses.replace(
        source,
        pytorch_weight_path=parent,
        checkpoint_base_dir=str(folder / "checkpoints"),
        exp_name="policy",
        num_workers=0,
        num_train_steps=1000,
        max_train_steps=1000,
        pytorch_save_steps=(500, 1000),
        pytorch_save_best_on_validation=False,
        ur10e_rtc_validation_interval=500,
        wandb_enabled=False,
        overwrite=False,
        resume=resume,
    )
    require(
        cfg.batch_size == 32
        and cfg.data.advantage_conditioned
        and cfg.checkpoint_dir == folder / "checkpoints" / POLICY / "policy",
        "wrong policy recipe or destination",
    )
    return cfg


def main(folder):
    require(
        folder in (BASE / "round1", BASE / "round2") and Path(train_pytorch.__file__).is_relative_to(BASE / "code"),
        "incorrect program or output",
    )
    require(
        os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
        and int(os.environ["WORLD_SIZE"]) == 4
        and torch.cuda.device_count() == 4,
        "require all and only PPU 4-7",
    )
    parent = read(BASE / "dagger.json")["source"]["path"]
    # The launcher decides this once, before rank 0 can create files.
    cfg = configuration(folder, parent, resume=os.environ["CONTINUE_RECAP"] == "1")
    train_pytorch.init_logging()
    train_pytorch.train_loop(cfg)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
