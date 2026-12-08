"""Export the 50 fixed-layout Stage 1 demonstrations as one LeRobot training split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import export

from openpi.models.pi0_config import Pi0Config


def training_manifest(manifest: dict) -> dict:
    episodes = [
        dict(row, split="train")
        for row in manifest["episodes"]
        if row.get("stage") == 1 and row.get("scene_group") in (0, 1, 2) and "split" in row
    ]
    if len(episodes) != 50 or {row["scene_group"] for row in episodes} != {0, 1, 2}:
        raise ValueError("Expected 50 Stage 1 demonstrations from scene groups 0, 1 and 2")
    return dict(manifest, episodes=episodes, horizon=Pi0Config(pi05=True).action_horizon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("episode_manifest.json"))
    args = parser.parse_args()
    selected = training_manifest(json.loads(args.manifest.read_text()))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "episode_manifest.json"
        export.put_json(path, selected)
        export.main(args.raw, args.output, path, splits=("train",), write_norm_stats=False)
