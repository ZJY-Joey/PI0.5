"""Task-scoped launchers for the existing OpenPI normalization and training scripts."""

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import sys

from openpi.training import config

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def main(presets: Sequence[config.TrainConfig]) -> None:
    # Resolve names through the same registry consumed by the scripts and policy server.
    configs = {preset.name: config.get_config(preset.name) for preset in presets}
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Print registered names, datasets and step budgets.")
    stats = commands.add_parser("stats", help="Compute normalization statistics for one preset.")
    stats.add_argument("name", choices=configs)
    stats.add_argument("--max-frames", type=int)
    train = commands.add_parser("train", help="Pass all options after the preset name to train_pytorch.py.")
    train.add_argument("name", choices=configs)
    train.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.command == "list":
        for cfg in configs.values():
            print(f"{cfg.name}\t{cfg.data.repo_id}\t{cfg.num_train_steps}")
        return

    if args.command == "stats":
        command = [str(_SCRIPTS / "compute_norm_stats.py"), "--config-name", args.name]
        if args.max_frames is not None:
            command.extend(["--max-frames", str(args.max_frames)])
    else:
        command = [str(_SCRIPTS / "train_pytorch.py"), args.name, *args.options]
    os.execv(sys.executable, [sys.executable, *command])
