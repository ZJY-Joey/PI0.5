"""Export successful UR10e first-slot demonstrations into LeRobot v2.1 splits."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import export

from openpi.training.config import get_config

CONFIG_NAME = "pi05_ur10e_yellow_block_slot1_action_expert"
CAPTURE_TASK = "place_yellow_block_in_empty_slot"
CAPTURE_OBJECT = "yellow_rectangular_block"
HOLDOUT_SIZE = 24


def build_manifest(
    raw: Path, *, horizon: int, prompt: str, seed: int, all_train: bool = False, holdout_size: int = HOLDOUT_SIZE
) -> dict:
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
        if metadata["capture_fps"] != export.FPS or frames != validation["num_frames"]:
            raise ValueError(f"Frame rate or count does not match the capture contract in {directory.name}")
        if frames < horizon:
            skipped[directory.name] = f"fewer than {horizon} frames"
            continue
        episodes.append({"episode": directory.name, "n": frames, "start": 0, "stop": frames, "gaps": []})

    if not episodes:
        raise ValueError("Found no eligible successful episodes")
    if holdout_size < 1:
        raise ValueError("Holdout size must be positive")
    if not all_train and len(episodes) <= 2 * holdout_size:
        raise ValueError(f"Found {len(episodes)} eligible successes; need more than {2 * holdout_size} to split")
    held_out = [] if all_train else random.Random(seed).sample([row["episode"] for row in episodes], 2 * holdout_size)
    validation_ids = set(held_out[:holdout_size])
    test_ids = set(held_out[holdout_size:])
    for row in episodes:
        episode = row["episode"]
        if episode in validation_ids:
            row["split"] = "val"
        elif episode in test_ids:
            row["split"] = "test"
        else:
            row["split"] = "train"
    return {"fps": export.FPS, "task": prompt, "horizon": horizon, "seed": seed, "episodes": episodes, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-name", default=CONFIG_NAME)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-train", action="store_true", help="Export every eligible episode in train")
    mode.add_argument("--holdout-size", type=int, default=HOLDOUT_SIZE, help="Number of episodes in each holdout split")
    args = parser.parse_args()
    if not args.raw.is_dir():
        raise FileNotFoundError(args.raw)
    if args.output.exists():
        raise FileExistsError(args.output)

    config = get_config(args.config_name)
    prompt = config.data.default_prompt
    manifest = build_manifest(
        args.raw,
        horizon=config.model.action_horizon,
        prompt=prompt,
        seed=config.seed,
        all_train=args.all_train,
        holdout_size=args.holdout_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".yellow-block-export-", dir=args.output.parent) as directory:
        staging = Path(directory)
        manifest_path = staging / "manifest.json"
        export.put_json(manifest_path, manifest)
        dataset = staging / "dataset"
        export.main(
            args.raw,
            dataset,
            manifest_path,
            splits=("train",) if args.all_train else ("train", "val", "test"),
            write_norm_stats=False,
            capture_task=CAPTURE_TASK,
            capture_object=CAPTURE_OBJECT,
            task_prompt=prompt,
        )
        dataset.rename(args.output)


if __name__ == "__main__":
    main()
