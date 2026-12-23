"""Export vegetable demonstrations using the original LeRobot command line."""

import argparse
from pathlib import Path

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    main(args.raw, args.out, args.manifest)
