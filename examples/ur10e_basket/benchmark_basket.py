"""Compare basket policies on shared random MuJoCo placements."""

import argparse
from contextlib import ExitStack
from contextlib import closing
import csv
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
from run_basket import DEFAULT_ACTION_HORIZON
from run_basket import DEFAULT_EXECUTE_STEPS
from run_basket import BasketScene
from run_basket import checkpoint_norm_stats_path
from run_basket import load_policy
from run_basket import rollout

import openpi

STAGES = {
    1: "fixed positions, vegetable yaw within 15 degrees",
    2: "fixed basket, random vegetable position and yaw",
    3: "random basket, vegetable and distractor apple positions and yaws",
}
MODELS = ("full", "action_expert", "lora_qv", "pi05_base")


# OpenPI's public Policy.infer accepts one observation. Use its shared transforms and
# sampler for batched benchmark inference.
def infer_batch(policy, observations, noise):
    """Apply the checkout's policy transforms and sample independent rollouts together."""
    import jax
    import jax.numpy as jnp

    from openpi.models.model import Observation

    inputs = [policy._input_transform(obs) for obs in observations]  # noqa: SLF001
    batch = jax.tree.map(lambda *values: np.stack(values), *inputs)
    kwargs = dict(policy._sample_kwargs)  # noqa: SLF001
    is_pytorch = policy._is_pytorch_model  # noqa: SLF001
    if is_pytorch:
        import torch

        device = policy._pytorch_device  # noqa: SLF001
        batch = jax.tree.map(lambda value: torch.from_numpy(value).to(device), batch)
        kwargs["noise"] = torch.from_numpy(noise).to(device)
    else:
        policy._rng, device = jax.random.split(policy._rng)  # noqa: SLF001
        batch = jax.tree.map(jnp.asarray, batch)
        kwargs["noise"] = jnp.asarray(noise)
    actions = policy._sample_actions(device, Observation.from_dict(batch), **kwargs)  # noqa: SLF001
    states = batch["state"]
    if is_pytorch:
        actions = actions.detach().cpu()
        states = states.detach().cpu()
    return [
        policy._output_transform({"actions": action, "state": state})["actions"]  # noqa: SLF001
        for action, state in zip(np.asarray(actions), np.asarray(states), strict=True)
    ]


def summarize(output, cases, models):
    rows = []
    for model in models:
        for stage in STAGES:
            stage_cases = [case for case in cases if case["stage"] == stage]
            results = []
            for case in stage_cases:
                path = output / model / f"stage-{stage}" / f"{case['trial']:03d}" / "result.json"
                if path.is_file():
                    results.append(json.loads(path.read_text()))
            lifted = sum(result["lifted_while_grasped"] for result in results)
            placed = sum(result["placed_successfully"] for result in results)
            rows.append(
                {
                    "model": model,
                    "stage": stage,
                    "planned": len(stage_cases),
                    "completed": len(results),
                    "lifted": lifted,
                    "placed": placed,
                    "lift_rate": lifted / len(results) if results else None,
                    "placement_rate": placed / len(results) if results else None,
                }
            )
    temp = output / ".summary.csv"
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output / "summary.csv")


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="parent of the three PyTorch exports")
    parser.add_argument(
        "--action-expert-checkpoint", type=Path, help="use a Stage 1 checkpoint step directory for action_expert"
    )
    parser.add_argument("--base", type=Path, default=root / "checkpoints/pretrained/pi05_base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--trials", type=int, default=50, help="number of shared scenes per stage")
    parser.add_argument("--seed", type=int, default=1208)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--horizon", type=int, default=DEFAULT_ACTION_HORIZON)
    parser.add_argument("--chunk", type=int, default=DEFAULT_EXECUTE_STEPS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokenized-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--videos-per-stage", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4, help="number of scenes per inference call")
    args = parser.parse_args()
    if min(args.trials, args.steps, args.batch_size) < 1 or args.seed < 0 or args.videos_per_stage < 0:
        parser.error("trials, steps and batch size must be positive, and seed and videos must be non-negative")
    if not 1 <= args.chunk <= args.horizon:
        parser.error("require 1 <= chunk <= horizon")
    if len(set(args.models)) != len(args.models):
        parser.error("each model may be selected once")
    weights = args.weights.resolve()
    checkpoints = {model: weights / model for model in MODELS[:-1]}
    if args.action_expert_checkpoint is not None:
        checkpoints["action_expert"] = args.action_expert_checkpoint.resolve()
    checkpoints["pi05_base"] = args.base.resolve()
    # Evaluate the pretrained network in the same seven-dimensional basket action space.
    base_stats = checkpoints["full"]
    for model in args.models:
        checkpoint = checkpoints[model]
        expected = (
            (checkpoint / "params", base_stats / "norm_stats.json")
            if model == "pi05_base"
            else (checkpoint / "model.safetensors", checkpoint_norm_stats_path(checkpoint))
        )
        for path in expected:
            if not path.exists():
                parser.error(f"missing {path}")

    cases = []
    for trial in range(1, args.trials + 1):
        for stage in STAGES:
            scene_seed, action_seed = np.random.SeedSequence([args.seed, stage, trial]).generate_state(2)
            cases.append(
                {"trial": trial, "stage": stage, "scene_seed": int(scene_seed), "action_seed": int(action_seed)}
            )
    protocol = {
        "inference_code": str(Path(openpi.__file__).resolve()),
        "scene_code": str(Path(__file__).resolve().with_name("run_basket.py")),
        "mujoco_version": mujoco.__version__,
        "stages": STAGES,
        "models": {model: str(checkpoints[model]) for model in args.models},
        "base_norm_stats": str(base_stats / "norm_stats.json") if "pi05_base" in args.models else None,
        "steps": args.steps,
        "horizon": args.horizon,
        "replan_every_frames": args.chunk,
        "tokenized_state": args.tokenized_state,
        "device": args.device,
        "videos_per_stage": args.videos_per_stage,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "cases": cases,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "protocol.json"
    contents = json.dumps(protocol, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != contents:
        parser.error("output directory already contains a different benchmark protocol")
    manifest.write_text(contents)
    summarize(args.out, cases, args.models)

    for model in args.models:
        pending = []
        for case in cases:
            stage, trial = case["stage"], case["trial"]
            destination = args.out / model / f"stage-{stage}" / f"{trial:03d}"
            if not (destination / "result.json").is_file():
                pending.append((case, destination))
        if not pending:
            continue
        checkpoint = checkpoints[model]
        kwargs = {"norm_stats_dir": base_stats} if model == "pi05_base" else {}
        print(f"Loading {model}: {checkpoint}", flush=True)
        policy, shape = load_policy(checkpoint, args.horizon, args.device, args.tokenized_state, **kwargs)
        pending = iter(pending)
        while group := list(islice(pending, args.batch_size)):
            start = time.monotonic()
            with ExitStack() as stack:
                rollouts, locations = [], []
                for case, destination in group:
                    stage, trial = case["stage"], case["trial"]
                    layout = "apple" if stage == 3 else "training"
                    scene = BasketScene(layout, stage=stage, scene_seed=case["scene_seed"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = stack.enter_context(TemporaryDirectory(dir=destination.parent, prefix=".trial-"))
                    trial_dir = Path(temporary) / "rollout"
                    trial_dir.mkdir()
                    trial_args = argparse.Namespace(
                        **{
                            **vars(args),
                            "out": trial_dir,
                            "layout": layout,
                            "checkpoint": checkpoint,
                            "replay": None,
                            "seed": case["action_seed"],
                        }
                    )
                    trial_run = rollout(scene, trial_args, shape, save_video=trial <= args.videos_per_stage, quiet=True)
                    rollouts.append(stack.enter_context(closing(trial_run)))
                    locations.append((trial_dir, destination))
                replies = [None] * len(group)
                for _ in range(0, args.steps, args.chunk):
                    requests = (trial.send(reply) for trial, reply in zip(rollouts, replies, strict=True))
                    observations, noise = zip(*requests, strict=True)
                    replies = infer_batch(policy, observations, np.stack(noise))

                for (case, _), trial_run, reply, (trial_dir, destination) in zip(
                    group, rollouts, replies, locations, strict=True
                ):
                    try:
                        trial_run.send(reply)
                    except StopIteration as finished:
                        result = finished.value
                    else:
                        raise RuntimeError("Rollout requested inference beyond its configured number of steps")
                    trial_dir.replace(destination)
                    print(
                        f"{model} stage {case['stage']} trial {case['trial']}/{args.trials}: "
                        f"lifted={result['lifted_while_grasped']} placed={result['placed_successfully']}",
                        flush=True,
                    )
            summarize(args.out, cases, args.models)
            print(f"{model}: evaluated {len(group)} scenes in {time.monotonic() - start:.1f}s", flush=True)
        del policy


if __name__ == "__main__":
    main()
