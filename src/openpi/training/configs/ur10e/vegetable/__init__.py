"""UR10e vegetable-in-basket training presets, in CLI order."""

# ruff: noqa: PLC0415 - config imports this module during registration.
import dataclasses

from openpi.models import pi0_config
from openpi.training import optimizer
from openpi.training.configs.ur10e import common


def get_configs():
    from openpi.training import config

    v3_data = config.LeRobotUr10eVegetableDataConfig(repo_id="vegetable_v21_h10/train", github_preprocessing=True)
    return [
        config.TrainConfig(
            name="pi05_ur10e_vegetable_stage1_action_expert",
            model=pi0_config.Pi0Config(pi05=True),
            data=config.LeRobotUr10eVegetableDataConfig(repo_id="vegetable_stage1_50/train"),
            pytorch_train_action_expert_only=True,
            num_train_steps=2_000,
            max_train_steps=4_000,
        ),
        config.TrainConfig(
            name="pi05_ur10e_vegetable_all157_action_expert_rtc",
            model=pi0_config.Pi0Config(
                pi05=True,
                rtc_training_max_delay=15,
                rtc_training_zero_delay_prob=0.2,
                action_loss_dim=7,
            ),
            data=config.LeRobotUr10eVegetableDataConfig(repo_id="vegetable_all157_h50/train"),
            pytorch_train_action_expert_only=True,
            lr_schedule=optimizer.CosineDecaySchedule(
                warmup_steps=1_000,
                peak_lr=2.5e-5,
                decay_steps=20_000,
                decay_lr=2.5e-6,
            ),
            num_train_steps=20_000,
            max_train_steps=20_000,
            save_interval=5_000,
            keep_period=5_000,
            policy_metadata={
                "action_horizon": 50,
                "execution_horizon": 20,
                "rtc_lead_steps": 10,
                "rtc_denoise_steps": 6,
                "rtc_training_max_delay": 15,
                "rtc_training_zero_delay_prob": 0.2,
            },
        ),
        dataclasses.replace(
            common.rtc_action_expert(
                "pi05_ur10e_vegetable_v3_finetune_from_cbr",
                v3_data,
                steps=6_000,
                save_steps=(3_000, 4_000, 5_000, 6_000),
            ),
            lr_schedule=optimizer.CosineDecaySchedule(
                warmup_steps=1_000, peak_lr=5e-5, decay_steps=6_000, decay_lr=2.5e-6
            ),
            optimizer=optimizer.AdamW(weight_decay=0.01),
        ),
        common.vlm_lora("pi05_ur10e_vegetable_v3_vlm_lora", v3_data),
        common.vlm_lora_from_base("pi05_ur10e_vegetable_v3_vlm_lora_from_base", v3_data),
    ]
