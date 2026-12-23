"""Export vegetable demonstrations using the original LeRobot command line."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from contract import TASK

from openpi.training import ur10e_export

# Keep the functions imported by existing data preparation scripts.
put_json = ur10e_export.put_json
jsonlines = ur10e_export.jsonlines
stats = ur10e_export.stats
normstats = ur10e_export.normstats
check_rotations = ur10e_export.check_rotations
encode_pair = ur10e_export.encode_pair
FPS = ur10e_export.FPS
CAMERAS = ur10e_export.CAMERAS
rgb224 = ur10e_export.rgb224
pose_on_home_branch = ur10e_export.pose_on_home_branch


def main(raw, out, manifest, *, splits=("train", "val", "test"), write_norm_stats=True):
    ur10e_export.export_splits(
        raw,
        out,
        manifest,
        capture_task="place_in_basket",
        capture_object="vegetable",
        task_prompt=TASK,
        grouped=True,
        splits=splits,
        write_norm_stats=write_norm_stats,
    )


def export_training_split(select: Callable[[dict], dict], description: str) -> None:
    """Run the Stage 1 or All157 selector before exporting a train-only split."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("episode_manifest.json"))
    args = parser.parse_args()
    selected = select(json.loads(args.manifest.read_text()))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "episode_manifest.json"
        put_json(path, selected)
        main(args.raw, args.output, path, splits=("train",), write_norm_stats=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    main(args.raw, args.out, args.manifest)
