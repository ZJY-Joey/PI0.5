import json
import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
from openpi.policies import recap5
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
from openpi.training.recap import real as real_recap
from openpi.training.recap.real import checkpoint as real_checkpoint
import openpi.transforms as transforms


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
    cfg_scale: float | None = None,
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
    scale = recap5.resolve_scale(checkpoint_dir, train_config.name, rtc_mode, cfg_scale)
    if scale is not None and norm_stats is not None:
        raise ValueError("RECAP-5 needs its bundled normalization")

    if (
        train_config.name == real_recap.CONFIG
        or (checkpoint_dir / "assets" / real_recap.ASSET / "norm_stats.json").is_file()
    ):
        lora = train_config.pytorch_vlm_lora
        if (
            train_config.name != real_recap.CONFIG
            or not train_config.data.advantage_conditioned
            or (train_config.data.assets.asset_id or train_config.data.repo_id) != real_recap.ASSET
            or norm_stats is not None
            or lora is None
            or (lora.rank, lora.alpha) != (16, 32)
            or train_config.model.rtc_training_max_delay != 15
            or rtc_mode != "v2"
        ):
            raise ValueError("Real RECAP requires its own normalization, positive-conditioned LoRA config and RTC v2")
        real_checkpoint.check(checkpoint_dir)

    if train_config.name.startswith("pi05_ur10e_yellow_v5_"):
        sources = json.loads((checkpoint_dir / "sources.json").read_text())
        if sources["config"] != train_config.name:
            raise ValueError(f"Checkpoint expects {sources['config']}, got {train_config.name}")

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
        if scale is not None:
            recap5.verify_loaded(model, checkpoint_dir)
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
        try:
            import torch  # noqa: PLC0415

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            pytorch_device = "cpu"

    policy = _policy.Policy(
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
    return recap5.guided_policy(policy, scale)
