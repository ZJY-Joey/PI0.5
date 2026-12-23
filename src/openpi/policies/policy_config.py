import dataclasses
import logging
import os
import pathlib
import pickle
from typing import Any

from flax import nnx
import jax.numpy as jnp
import numpy as np
import safetensors
import torch

import openpi.models.model as _model
import openpi.policies.policy as _policy
from openpi.shared import normalize
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def _saved_config(root: pathlib.Path) -> dict:
    path = root / "metadata.pt"
    if not path.exists():
        return {}
    try:
        # TrainConfig.freeze_filter is the only non-primitive in the UR10e training metadata.
        with torch.serialization.safe_globals([nnx.Nothing]):
            metadata = torch.load(path, map_location="cpu", weights_only=True)
        saved = metadata["config"]
        if not isinstance(saved, dict) or not isinstance(saved.get("name"), str) or not saved["name"]:
            raise ValueError("Missing training config name")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot safely read the training config from {path}") from exc
    return saved


def _check_weight_shapes(path: pathlib.Path, config: _config.TrainConfig) -> None:
    # Meta tensors carry shapes without allocating the full PyTorch model or reading tensor payloads.
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
    with torch.device("meta"):
        expected = config.model.create_pytorch(config).state_dict(keep_vars=True)
    try:
        with safetensors.safe_open(path, framework="pt", device="cpu") as weights:
            keys = set(weights.keys())
            # save_model stores tied parameters (e.g. embedding and LM head) only once.
            present = {id(expected[key]) for key in keys if key in expected}
            missing = sorted(key for key, value in expected.items() if id(value) not in present)
            extra = sorted(keys - expected.keys())
            if missing or extra:
                raise ValueError(
                    f"Weight keys do not match {config.name}. Check the base model and LoRA adapters. "
                    f"Missing {len(missing)} {missing[:2]}, unexpected {len(extra)} {extra[:2]}"
                )
            if len(present) != len(keys):
                raise ValueError(f"{config.name}: multiple copies of a tied weight, expected one safetensors key")
            for key in sorted(keys):
                tensor = weights.get_slice(key)
                shape = tuple(tensor.get_shape())
                if shape != tuple(expected[key].shape):
                    raise ValueError(f"{config.name}: {key} has shape {shape}, expected {tuple(expected[key].shape)}")
                if expected[key].is_floating_point() and tensor.get_dtype() not in {"BF16", "F16", "F32"}:
                    raise ValueError(f"{config.name}: unsupported tensor dtype {tensor.get_dtype()} for {key}")
    except safetensors.SafetensorError as exc:
        raise ValueError(f"Cannot read safetensors header at {path}") from exc


def resolve_ur10e_checkpoint(root: pathlib.Path, *, name: str = "", task: str | None = None) -> _config.TrainConfig:
    """Resolve a local UR10e checkpoint without guessing a preset from its directory name."""
    weights = root / "model.safetensors"
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"Missing or empty checkpoint: {weights}")
    saved = _saved_config(root)
    if not saved and not name:
        raise ValueError("Missing metadata.pt. Supply the original training name via --policy.config or tmux --config.")
    if saved and name and saved["name"] != name:
        raise ValueError(f"Requested {name} but metadata.pt specifies {saved['name']}")
    config = _config.get_config(name or saved["name"])
    if config.name.startswith("pi05_ur10e_vegetable_"):
        actual_task = "vegetable"
    elif config.name.startswith("pi05_ur10e_yellow_"):
        actual_task = "yellow_block"
    else:
        raise ValueError(f"Expected a registered UR10e checkpoint, got {config.name}")
    if task and task != actual_task:
        raise ValueError(f"Launcher task {task} cannot use {actual_task} checkpoint {config.name}")

    for section, keys in (
        (
            "model",
            (
                "pi05",
                "action_dim",
                "action_horizon",
                "discrete_state_input",
                "rtc_training_max_delay",
                "max_token_len",
                "action_loss_dim",
            ),
        ),
        ("data", ("repo_id", "github_preprocessing", "default_prompt")),
        ("pytorch_vlm_lora", ("rank", "alpha")),
    ):
        if section not in saved:
            continue
        record = saved[section]
        preset = getattr(config, section)
        if record is None and preset is None:
            continue
        if not isinstance(record, dict) or preset is None:
            raise ValueError(f"{config.name}: incompatible {section} metadata")
        for key in keys:
            if key in record and record[key] != getattr(preset, key):
                raise ValueError(f"{config.name}: metadata mismatch for {section}.{key}")

    asset_id = config.data.assets.asset_id or config.data.repo_id
    saved_assets = saved.get("data", {}).get("assets") or {}
    if not isinstance(saved_assets, dict) or saved_assets.get("asset_id") not in (None, asset_id):
        raise ValueError(f"{config.name}: metadata mismatch for data.assets.asset_id")
    stats_dir = root / "assets" / asset_id
    stats = normalize.load(stats_dir)
    for key in ("state", "actions"):
        if key not in stats:
            raise ValueError(f"Missing {key} normalization in {stats_dir}")
        for field in ("mean", "std", "q01", "q99"):
            values = getattr(stats[key], field)
            if values is None or values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError(f"Expected 7 finite values for {key}.{field} in {stats_dir}")
        if np.any(stats[key].q01 > stats[key].q99) or np.any(stats[key].std < 0):
            raise ValueError(f"Invalid {key} normalization in {stats_dir}")
    _check_weight_shapes(weights, config)
    return config


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
    rtc_mode: _policy.RtcMode | None = None,
    rtc_denoise_steps: int | None = None,
    rtc_prefix_attention_schedule: _policy.RtcPrefixAttentionSchedule = "exp",
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".
        rtc_mode: Optional Real-Time Chunking mode ("v1" inference-time guided or "v2" training-time conditioned).
        rtc_denoise_steps: Number of denoising steps to use when rtc_mode is enabled.
        rtc_prefix_attention_schedule: Overlap decay profile used by V1 RTC ("exp" or "linear").

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safetensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)
    if rtc_mode is not None:
        if rtc_mode not in ("v1", "v2"):
            raise ValueError(f"Unsupported rtc_mode: {rtc_mode!r} (expected 'v1' or 'v2')")
        if not is_pytorch or train_config.model.model_type != _model.ModelType.PI05:
            raise ValueError(f"RTC {rtc_mode} requires a PyTorch pi0.5 checkpoint")
        if rtc_mode == "v2" and getattr(train_config.model, "rtc_training_max_delay", 0) <= 0:
            raise ValueError("V2 training-time RTC requires a config with rtc_training_max_delay > 0")
        if rtc_denoise_steps is None or rtc_denoise_steps < 1:
            raise ValueError("RTC denoising steps must be positive")
    elif rtc_denoise_steps is not None:
        raise ValueError("rtc_denoise_steps requires rtc_mode ('v1' or 'v2')")

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        if train_config.pytorch_vlm_lora is None:
            model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    else:
        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    # Determine the device to use for PyTorch models
    if is_pytorch and pytorch_device is None:
        pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        rtc_mode=rtc_mode,
        rtc_denoise_steps=rtc_denoise_steps,
        rtc_prefix_attention_schedule=rtc_prefix_attention_schedule,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
