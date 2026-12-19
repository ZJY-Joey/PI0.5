"""Run one offline real RECAP prediction through the same policy factory used by the slot launcher."""

import argparse
import json
from pathlib import Path

import numpy as np

from openpi.training.recap import HORIZON
from openpi.training.recap import PROMPT
from openpi.training.recap import real


def observation(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        obs = {"prompt": PROMPT}
        for key in ("image", "wrist_image"):
            rgb = data[key]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
                raise ValueError(f"{key} must be a uint8 HWC RGB image")
            obs[key] = rgb
        state = data["state"].astype(np.float32)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected finite 7D TCP and gripper state")
        obs["state"] = state
        if "prefix_actions" in data or "prefix_delay" in data:
            if not {"prefix_actions", "prefix_delay"}.issubset(data.files):
                raise ValueError("Supply both prefix_actions and prefix_delay")
            prefix = data["prefix_actions"].astype(np.float32)
            delay = data["prefix_delay"].item()
            if (
                type(delay) is not int
                or not 1 <= delay <= 15
                or prefix.shape != (delay, 7)
                or not np.isfinite(prefix).all()
            ):
                raise ValueError("Expected 1 to 15 finite 7D prefix actions matching prefix_delay")
            obs.update(prefix_actions=prefix, prefix_delay=delay)
        return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True, help="NPZ with image, wrist_image and state")
    parser.add_argument("--output", type=Path, help="Write a new .npy file. Defaults to printing the actions.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.suffix != ".npy"):
        parser.error("--output must be a new .npy file")
    obs = observation(args.observation)

    from scripts import serve_policy  # noqa: PLC0415

    request = serve_policy.Args(
        policy=serve_policy.Checkpoint(config=real.CONFIG, dir=str(args.checkpoint.resolve(strict=True))),
        rtc=True,
        rtc_version="v2",
    )
    policy = serve_policy.create_policy(request)
    noise = np.random.default_rng(args.seed).standard_normal((HORIZON, 32), dtype=np.float32)
    actions = policy.infer(obs, noise=noise)["actions"]
    if actions.shape != (HORIZON, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    result = {"shape": list(actions.shape), "config": real.CONFIG, "advantage": "positive"}
    if "prefix_delay" in obs:
        delta = actions[: obs["prefix_delay"]] - obs["prefix_actions"]
        result["prefix_max_error"] = float(np.max(np.abs(delta)))
        if not np.allclose(delta, 0, atol=1e-4):
            raise ValueError("RTC prefix was not preserved")
    if args.output:
        with args.output.open("xb") as f:
            np.save(f, actions, allow_pickle=False)
        result["output"] = str(args.output)
    else:
        result["actions"] = actions.tolist()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
