"""Export the yellow first-slot RTC split (52 train, 12 validation, 12 test).

The sampling order and eligibility checks follow devel/recap at b6f4c98.
"""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from openpi.shared.ur10e_cameras import FPS
from openpi.training import ur10e_export
from openpi.training.config import TrainConfig
from openpi.training.config import get_config

CONFIG_NAME = "pi05_ur10e_yellow_block_slot1_rtc_52_12_12_action_expert"
CAPTURE_TASK = "place_yellow_block_in_empty_slot"
CAPTURE_OBJECT = "yellow_rectangular_block"
HOLDOUT_SIZE = 12


def build_manifest(raw: Path, config: TrainConfig) -> dict:
    episodes = []
    skipped = {}
    for directory in sorted(raw.glob("episode_*")):
        if not directory.is_dir():
            continue
        if not (directory / "READY").is_file():
            skipped[directory.name] = "missing READY"
            continue
        metadata = json.loads((directory / "metadata.json").read_text())
        validation = json.loads((directory / "validation.json").read_text())
        if (metadata.get("task"), metadata.get("object")) != (CAPTURE_TASK, CAPTURE_OBJECT):
            raise ValueError(f"Unexpected capture task or object in {directory.name}")
        if metadata.get("outcome") != "success":
            skipped[directory.name] = f"outcome: {metadata.get('outcome')}"
            continue
        if not metadata.get("eligible_for_training_export") or not validation.get("valid") or validation.get("errors"):
            skipped[directory.name] = "capture did not pass export validation"
            continue
        frames = metadata["num_frames"]
        if metadata["capture_fps"] != FPS or frames != validation["num_frames"]:
            raise ValueError(f"Frame rate or count does not match the capture contract in {directory.name}")
        if frames < config.model.action_horizon:
            skipped[directory.name] = f"fewer than {config.model.action_horizon} frames"
            continue
        episodes.append({"episode": directory.name, "n": frames, "start": 0, "stop": frames, "gaps": []})

    # This preset is tied to a specific split. Check before writing any output.
    if len(episodes) != 76:
        raise ValueError(f"Expected 76 eligible first-slot episodes, found {len(episodes)}")
    held_out = random.Random(config.seed).sample([row["episode"] for row in episodes], 2 * HOLDOUT_SIZE)
    validation_ids = set(held_out[:HOLDOUT_SIZE])
    test_ids = set(held_out[HOLDOUT_SIZE:])
    for row in episodes:
        if row["episode"] in validation_ids:
            row["split"] = "val"
        elif row["episode"] in test_ids:
            row["split"] = "test"
        else:
            row["split"] = "train"
    return {
        "fps": FPS,
        "task": config.data.default_prompt,
        "horizon": config.model.action_horizon,
        "seed": config.seed,
        "episodes": episodes,
        "skipped": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.raw.is_dir():
        raise FileNotFoundError(args.raw)
    if args.output.exists():
        raise FileExistsError(args.output)

    config = get_config(CONFIG_NAME)
    manifest = build_manifest(args.raw, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".yellow-block-export-", dir=args.output.parent) as directory:
        staging = Path(directory)
        manifest_path = staging / "manifest.json"
        ur10e_export.put_json(manifest_path, manifest)
        dataset = staging / "dataset"
        ur10e_export.export_splits(
            args.raw,
            dataset,
            manifest_path,
            capture_task=CAPTURE_TASK,
            capture_object=CAPTURE_OBJECT,
            task_prompt=config.data.default_prompt,
            grouped=False,
        )
        dataset.rename(args.output)


if __name__ == "__main__":
    main()
