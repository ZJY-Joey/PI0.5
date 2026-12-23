"""UR10e yellow-block insertion training presets, in CLI order."""

# ruff: noqa: PLC0415 - config imports this module during registration.
import dataclasses

from openpi.models import pi0_config
from openpi.training.configs.ur10e import common


def get_configs():
    from openpi.training import config

    # Both tasks use the same two-camera LeRobot adapter. Keep the slot prompt local.
    slot = config.LeRobotUr10eVegetableDataConfig(
        repo_id="ur10e_yellow_block_slot_20261210/train",
        github_preprocessing=True,
        default_prompt="Insert the yellow block into the first slot of the tray.",
    )
    rtc = dataclasses.replace(slot, repo_id="ur10e_yellow_block_slot_20261210_rtc_52_12_12/train")
    rtc_save_steps = (2_000, 3_000, 4_000)

    return [
        config.TrainConfig(
            name="pi05_ur10e_yellow_block_slot1_action_expert",
            model=pi0_config.Pi0Config(pi05=True, pytorch_image_augmentation=False),
            data=slot,
            pytorch_train_action_expert_only=True,
            num_train_steps=6_000,
            max_train_steps=6_000,
            pytorch_save_steps=(3_000, 4_000, 5_000, 6_000),
        ),
        dataclasses.replace(
            common.vlm_lora(
                "pi05_ur10e_yellow_block_slot1_vlm_lora",
                dataclasses.replace(slot, repo_id="ur10e_yellow_block_slot_20261210_all/train"),
            ),
            ur10e_rtc_validation_interval=None,
        ),
        dataclasses.replace(
            common.vlm_lora_from_base("pi05_ur10e_yellow_block_slot1_vlm_lora_from_base", slot),
            pytorch_save_best_on_validation=False,
        ),
        common.rtc_action_expert(
            "pi05_ur10e_yellow_block_slot1_rtc_52_12_12_action_expert",
            rtc,
            steps=4_000,
            save_steps=rtc_save_steps,
        ),
        common.vlm_lora("pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora", rtc),
        common.vlm_lora_from_base(
            "pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base", rtc, save_steps=rtc_save_steps
        ),
        *[
            common.vlm_lora_from_base(
                f"pi05_ur10e_yellow_v3_{variant}",
                dataclasses.replace(slot, repo_id=f"yellow_v3_{variant}/train"),
                steps=11_000,
                save_steps=(5_000, 7_000, 9_000, 11_000),
            )
            for variant in ("sim", "mix")
        ],
    ]
