"""Task-independent UR10e RTC and VLM LoRA recipes."""

# ruff: noqa: PLC0415 - config imports the preset modules during registration.
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from openpi.models import pi0_config
from openpi.training import optimizer

if TYPE_CHECKING:
    from openpi.training import config


def rtc_action_expert(
    name: str, data: config.DataConfigFactory, *, steps: int, save_steps: tuple[int, ...]
) -> config.TrainConfig:
    """Build a fresh model for each preset. The PyTorch trainer sets its dtype in place."""
    from openpi.training import config

    return config.TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(
            pi05=True,
            pytorch_compile_mode=None,
            pytorch_image_augmentation=False,
            rtc_training_max_delay=15,
            rtc_training_zero_delay_prob=0.2,
            action_loss_dim=7,
        ),
        data=data,
        pytorch_train_action_expert_only=True,
        batch_size=32,
        num_train_steps=steps,
        max_train_steps=steps,
        pytorch_save_steps=save_steps,
        ur10e_rtc_validation_interval=500,
        policy_metadata={
            "action_horizon": 50,
            "execution_horizon": 20,
            "rtc_denoise_steps": 10,
            "rtc_training_max_delay": 15,
        },
    )


def vlm_lora(name: str, data: config.DataConfigFactory) -> config.TrainConfig:
    """Continue from an action-expert checkpoint with a lower expert learning rate."""
    from openpi.training import config

    return dataclasses.replace(
        rtc_action_expert(name, data, steps=2_000, save_steps=(1_000, 2_000)),
        pytorch_vlm_lora=config.PytorchVlmLoraConfig(),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=200, peak_lr=2.5e-5, decay_steps=2_000, decay_lr=2.5e-6),
        optimizer=optimizer.AdamW(weight_decay=0.01),
    )


def vlm_lora_from_base(
    name: str, data: config.DataConfigFactory, *, steps: int = 4_000, save_steps: tuple[int, ...] = (2_000, 4_000)
) -> config.TrainConfig:
    """Train both parameter groups from the same dense base checkpoint."""
    from openpi.training import config

    return dataclasses.replace(
        rtc_action_expert(name, data, steps=steps, save_steps=save_steps),
        pytorch_vlm_lora=config.PytorchVlmLoraConfig(),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=5e-5, decay_steps=steps, decay_lr=2.5e-6),
        optimizer=optimizer.AdamW(weight_decay=0.01),
    )
