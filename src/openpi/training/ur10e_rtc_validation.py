"""Fixed-window flow and recorded-observation handoff evaluation for UR10e."""

import dataclasses
import json

import jax
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
import numpy as np
import torch

from openpi.models import model as _model
from openpi.training import data_loader
from openpi.transforms import Unnormalize


def load_split(config, train_data_config, split="val"):
    repo_id = train_data_config.repo_id.rsplit("/", 1)[0] + f"/{split}"
    eval_config = dataclasses.replace(train_data_config, repo_id=repo_id)
    dataset = data_loader.create_torch_dataset(eval_config, config.model.action_horizon, config.model)
    dataset = data_loader.transform_dataset(dataset, eval_config)
    meta = HF_LEROBOT_HOME / repo_id / "meta"
    lengths = {
        ep["episode_index"]: ep["length"]
        for line in (meta / "episodes.jsonl").read_text().splitlines()
        if line and (ep := json.loads(line))
    }
    episodes = json.loads((meta / "full_windows.json").read_text())
    for episode in episodes:
        episode["length"] = lengths[episode["episode_index"]]
    return dataset, episodes


@torch.no_grad()
def evaluate(model, dataset, episodes, norm_stats, device, *, batch_size=4):
    model_was_training = model.training
    model.eval()
    try:
        return _evaluate(model, dataset, episodes, norm_stats, device, batch_size=batch_size)
    finally:
        model.train(model_was_training)


def _evaluate(model, dataset, episodes, norm_stats, device, *, batch_size):
    horizon = model.config.action_horizon
    action_dim = model.config.action_loss_dim
    delay, execute, denoise = 5, 15, 10
    generator = torch.Generator(device=device).manual_seed(1234)
    rng = np.random.default_rng(1234)

    def batch(indices):
        samples = [dataset[int(index)] for index in indices]
        data = jax.tree.map(lambda *values: torch.as_tensor(np.stack(values), device=device), *samples)
        return _model.Observation.from_dict(data), data["actions"].float()

    def gaussian(shape):
        return torch.randn(shape, device=device, generator=generator)

    starts = rng.choice(len(dataset), size=min(len(dataset), 96), replace=False)
    totals = {"val_loss_d0": 0.0, "val_loss_rtc": 0.0, "val_loss_boundary": 0.0}
    for start in range(0, len(starts), batch_size):
        observation, actions = batch(starts[start : start + batch_size])
        n = len(actions)
        noise = gaussian(actions.shape)
        time = torch.rand(n, device=device, generator=generator) * 0.999 + 0.001
        losses_d0 = model(
            observation,
            actions,
            noise,
            time,
            torch.zeros(n, device=device, dtype=torch.long),
            return_per_token_loss=True,
        )
        losses_rtc = model(
            observation,
            actions,
            noise,
            time,
            torch.full((n,), delay, device=device, dtype=torch.long),
            return_per_token_loss=True,
        )
        totals["val_loss_d0"] += losses_d0.mean(dim=(1, 2)).sum().item()
        totals["val_loss_rtc"] += losses_rtc[:, delay:].mean(dim=(1, 2)).sum().item()
        totals["val_loss_boundary"] += losses_rtc[:, delay : delay + 4].mean(dim=(1, 2)).sum().item()
    metrics = {key: value / len(starts) for key, value in totals.items()}

    to_physical = Unnormalize({"actions": norm_stats["actions"]}, use_quantiles=True)

    def physical(tensor):
        actions = tensor[0, :, :action_dim].float().cpu().numpy()
        return to_physical({"actions": actions})["actions"]

    rollout = []
    for stage in (1, 2, 3):
        selected = [ep for ep in episodes if ep.get("stage", 1) == stage][:2]
        for episode in selected:
            length = episode["length"]
            if length < horizon + execute + 10:
                continue
            first = episode["global_start"] + length // 3
            obs1, gt1 = batch([first])
            obs2, gt2 = batch([first + execute])
            chunk1 = model.sample_actions(device, obs1, noise=gaussian(gt1.shape), num_steps=denoise)
            noise = gaussian(gt2.shape)
            chunk2_open = model.sample_actions(device, obs2, noise=noise, num_steps=denoise)
            chunk2_rtc = model.sample_actions(
                device,
                obs2,
                noise=noise,
                num_steps=denoise,
                prefix_actions=chunk1[:, execute : execute + delay, :action_dim],
                prefix_delay=delay,
            )
            p1, p2, p2_rtc = map(physical, (chunk1, chunk2_open, chunk2_rtc))
            error_1 = p1 - physical(gt1)
            error_2 = (p2_rtc - physical(gt2))[delay:]
            previous = p1[execute + delay - 1, :3]
            rollout.append(
                {
                    "val_pos_rmse_d0_mm": float(np.sqrt(np.mean(np.sum(error_1[:, :3] ** 2, axis=-1))) * 1000),
                    "val_pos_rmse_rtc_mm": float(np.sqrt(np.mean(np.sum(error_2[:, :3] ** 2, axis=-1))) * 1000),
                    "val_rot_rmse_rtc_deg": float(np.rad2deg(np.sqrt(np.mean(np.sum(error_2[:, 3:6] ** 2, axis=-1))))),
                    "val_grip_mae_rtc": float(np.mean(np.abs(error_2[:, 6]))),
                    "val_jump_open_mm": float(np.linalg.norm(p2[delay, :3] - previous) * 1000),
                    "val_jump_rtc_mm": float(np.linalg.norm(p2_rtc[delay, :3] - previous) * 1000),
                }
            )
    if rollout:
        metrics.update({key: float(np.mean([row[key] for row in rollout])) for key in rollout[0]})
    metrics.update(val_windows=len(starts), val_rollouts=len(rollout))
    return metrics
