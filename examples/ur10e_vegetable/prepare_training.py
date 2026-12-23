"""Shared train-only export. The calling recipe selects eligible episodes."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import export


def run(select: Callable[[dict], dict], description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("episode_manifest.json"))
    args = parser.parse_args()
    selected = select(json.loads(args.manifest.read_text()))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "episode_manifest.json"
        export.put_json(path, selected)
        export.main(args.raw, args.output, path, splits=("train",), write_norm_stats=False)
