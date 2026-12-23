"""Export the 50 fixed-layout Stage 1 demonstrations as one LeRobot training split."""

import prepare_training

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
    prepare_training.run(training_manifest, __doc__)
