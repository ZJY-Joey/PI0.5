"""Export all 157 accepted UR10e vegetable demonstrations as one LeRobot training split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import export

from openpi.models.pi0_config import Pi0Config


def training_manifest(manifest: dict) -> dict:
    episodes = [
        dict(row, split="train") for row in manifest["episodes"] if "split" in row and row.get("outcome") == "success"
    ]
    stages = {row.get("stage") for row in episodes}
    if len(episodes) != 157 or stages != {1, 2, 3}:
        raise ValueError(
            f"Expected 157 accepted demonstrations across stages 1, 2 and 3, got {len(episodes)} ({stages})"
        )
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
