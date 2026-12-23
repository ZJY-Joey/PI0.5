"""Compatibility checks for the UR10e presets used by training and saved checkpoints."""

import dataclasses
import sys

import pytest

from openpi.models import tokenizer
from openpi.training import config
from openpi.training import optimizer
from openpi.training import weight_loaders

_SLOT = "ur10e_yellow_block_slot_20261210"
_RTC = f"{_SLOT}_rtc_52_12_12"
_PRESETS = [
    # CLI suffix, dataset, training steps in the original registration order.
    ("vegetable_stage1_action_expert", "vegetable_stage1_50", 2_000),
    ("vegetable_all157_action_expert_rtc", "vegetable_all157_h50", 20_000),
    ("vegetable_v3_finetune_from_cbr", "vegetable_v21_h10", 6_000),
    ("vegetable_v3_vlm_lora", "vegetable_v21_h10", 2_000),
    ("vegetable_v3_vlm_lora_from_base", "vegetable_v21_h10", 4_000),
    ("yellow_block_slot1_action_expert", _SLOT, 6_000),
    ("yellow_block_slot1_vlm_lora", f"{_SLOT}_all", 2_000),
    ("yellow_block_slot1_vlm_lora_from_base", _SLOT, 4_000),
    ("yellow_block_slot1_rtc_52_12_12_action_expert", _RTC, 4_000),
    ("yellow_block_slot1_rtc_52_12_12_vlm_lora", _RTC, 2_000),
    ("yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base", _RTC, 4_000),
    ("yellow_v3_sim", "yellow_v3_sim", 11_000),
    ("yellow_v3_mix", "yellow_v3_mix", 11_000),
]


def test_registration_order_and_independent_models():
    presets = [c for c in config._CONFIGS if c.name.startswith("pi05_ur10e_")]  # noqa: SLF001
    assert [c.name for c in presets] == [f"pi05_ur10e_{suffix}" for suffix, _, _ in _PRESETS]
    # train_pytorch sets model.dtype in place.
    assert len({id(c.model) for c in presets}) == len(presets)


@pytest.mark.parametrize(("suffix", "dataset", "steps"), _PRESETS)
def test_preset(suffix, dataset, steps):
    cfg = config.get_config(f"pi05_ur10e_{suffix}")
    assert cfg.data.repo_id == f"{dataset}/train"
    assert cfg.num_train_steps == steps
    assert cfg.max_train_steps == (4_000 if suffix == "vegetable_stage1_action_expert" else steps)
    assert cfg.model.pi05
    assert cfg.pytorch_train_action_expert_only
    assert cfg.pytorch_weight_path is None
    assert isinstance(cfg.weight_loader, weight_loaders.NoOpWeightLoader)
    assert cfg.batch_size == 32
    assert cfg.model.action_horizon == 50
    if suffix.startswith("vegetable_"):
        assert cfg.data.default_prompt == "Place the vegetable in the basket."
    else:
        assert cfg.data.default_prompt == "Insert the yellow block into the first slot of the tray."


@pytest.mark.parametrize(
    ("suffix", "preprocess"),
    [
        ("vegetable_stage1_action_expert", False),
        ("vegetable_v3_vlm_lora", True),
        ("yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base", True),
    ],
)
def test_data_transforms(monkeypatch, tmp_path, suffix, preprocess):
    # Construct the actual transform chain without downloading a tokenizer.
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda max_len: object())
    cfg = config.get_config(f"pi05_ur10e_{suffix}")
    data = cfg.data.create(tmp_path, cfg.model)
    assert data.asset_id == cfg.data.repo_id
    assert data.prompt_from_task
    assert data.model_transforms.inputs[0].prompt == cfg.data.default_prompt
    assert data.data_transforms.inputs[0].letterbox is preprocess
    assert bool(data.training_transforms) is preprocess
    assert data.norm_stats_from_raw_frames is preprocess


def test_rtc_action_experts_keep_distinct_optimizers():
    vegetable = config.get_config("pi05_ur10e_vegetable_v3_finetune_from_cbr")
    slot = config.get_config("pi05_ur10e_yellow_block_slot1_rtc_52_12_12_action_expert")
    assert vegetable.model == slot.model
    assert vegetable.model.rtc_training_max_delay == 15
    assert vegetable.model.rtc_training_zero_delay_prob == 0.2
    assert vegetable.model.action_loss_dim == 7
    assert vegetable.policy_metadata == slot.policy_metadata
    assert vegetable.ur10e_rtc_validation_interval == slot.ur10e_rtc_validation_interval == 500
    assert vegetable.optimizer == optimizer.AdamW(weight_decay=0.01)
    assert vegetable.lr_schedule == optimizer.CosineDecaySchedule(peak_lr=5e-5, decay_steps=6_000)
    assert slot.optimizer == optimizer.AdamW()
    assert slot.lr_schedule == optimizer.CosineDecaySchedule()
    assert slot.pytorch_save_steps == (2_000, 3_000, 4_000)


def test_slot_lora_validation_and_save_overrides():
    continuation = config.get_config("pi05_ur10e_yellow_block_slot1_vlm_lora")
    base = config.get_config("pi05_ur10e_yellow_block_slot1_vlm_lora_from_base")
    rtc = config.get_config("pi05_ur10e_yellow_block_slot1_rtc_52_12_12_vlm_lora_from_base")
    assert continuation.ur10e_rtc_validation_interval is None
    assert continuation.lr_schedule.peak_lr == 2.5e-5
    assert base.ur10e_rtc_validation_interval == rtc.ur10e_rtc_validation_interval == 500
    assert not base.pytorch_save_best_on_validation
    assert rtc.pytorch_save_best_on_validation
    assert base.pytorch_save_steps == (2_000, 4_000)
    assert rtc.pytorch_save_steps == (2_000, 3_000, 4_000)


@pytest.mark.parametrize("variant", ["sim", "mix"])
def test_yellow_v3(variant):
    cfg = config.get_config(f"pi05_ur10e_yellow_v3_{variant}")
    assert cfg.pytorch_vlm_lora == config.PytorchVlmLoraConfig(rank=16, alpha=32, dropout=0.05, peak_lr=5e-5)
    assert cfg.lr_schedule == optimizer.CosineDecaySchedule(warmup_steps=300, peak_lr=5e-5, decay_steps=11_000)
    assert cfg.pytorch_save_steps == (5_000, 7_000, 9_000, 11_000)


@pytest.mark.parametrize("name", ["pi05_ur10e_vegetable_v3_vlm_lora_from_base", "pi05_ur10e_yellow_v3_mix"])
def test_training_cli(monkeypatch, name):
    args = ["train_pytorch.py", name, "--exp-name", "test", "--pytorch-weight-path", "weights", "--no-wandb-enabled"]
    monkeypatch.setattr(sys, "argv", args)
    expected = dataclasses.replace(
        config.get_config(name), exp_name="test", pytorch_weight_path="weights", wandb_enabled=False
    )
    assert config.cli() == expected
