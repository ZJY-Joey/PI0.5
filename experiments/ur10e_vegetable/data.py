"""Adapt the pre-normalized paired camera samples to the PyTorch policy."""

from collections import Counter

import numpy as np
from openpi.models.model import Observation
from openpi.models.tokenizer import PaligemmaTokenizer
from samples import VegetableSamples
import torch
from torch.nn import functional
from torch.utils.data import DataLoader
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import default_collate


def make_loader(root, draws, microbatch, seed, *, smoke, skip=0):
    dataset = VegetableSamples(root, "train")
    counts = Counter()
    for ep in dataset.episodes:
        counts[ep["stage"]] += ep["valid_starts"]
    if not smoke and set(counts) != {1, 2, 3}:
        raise ValueError(f"Expected three training stages, got {counts}")
    weights = torch.cat(
        [torch.full((ep["valid_starts"],), 1 / counts[ep["stage"]], dtype=torch.double) for ep in dataset.episodes]
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights, draws, replacement=True, generator=generator)
    indices = list(sampler)[skip:]
    return DataLoader(dataset, batch_size=microbatch, sampler=indices, collate_fn=default_collate, generator=generator)


def model_inputs(batch, tokenizer: PaligemmaTokenizer, config, device):
    state = batch["state"]
    # Match openpi's discrete-state prompt before padding the continuous features.
    tokens, masks = zip(
        *(tokenizer.tokenize(p, s.numpy()) for p, s in zip(batch["prompt"], state, strict=True)), strict=True
    )
    external = batch["image"].to(device)
    wrist = batch["wrist_image"].to(device)
    visible = torch.ones(len(state), dtype=torch.bool, device=device)
    observation = Observation.from_dict(
        {
            "image": {"base_0_rgb": external, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": torch.zeros_like(wrist)},
            "image_mask": {"base_0_rgb": visible, "left_wrist_0_rgb": visible, "right_wrist_0_rgb": ~visible},
            "state": functional.pad(state.to(device), (0, config.action_dim - state.shape[-1])),
            "tokenized_prompt": torch.as_tensor(np.stack(tokens), device=device),
            "tokenized_prompt_mask": torch.as_tensor(np.stack(masks), device=device),
        }
    )
    actions = batch["actions"].to(device)
    if actions.shape[1:] != (config.action_horizon, 7):
        raise ValueError(f"Invalid action dimensions {actions.shape}")
    return observation, functional.pad(actions, (0, config.action_dim - 7))
