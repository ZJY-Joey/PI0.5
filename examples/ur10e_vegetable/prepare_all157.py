"""Export all 157 accepted UR10e vegetable demonstrations as one LeRobot training split."""

import prepare_training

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
    prepare_training.run(training_manifest, __doc__)
