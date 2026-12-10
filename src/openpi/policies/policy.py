from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, Literal, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy
RtcMode: TypeAlias = Literal["v1", "v2"]
RtcPrefixAttentionSchedule: TypeAlias = Literal["exp", "linear"]


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        rtc_mode: RtcMode | None = None,
        rtc_denoise_steps: int | None = None,
        rtc_prefix_attention_schedule: RtcPrefixAttentionSchedule = "exp",
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
            rtc_mode: Optional Real-Time Chunking mode:
                      - "v1": inference-time gradient-guided RTC (Black et al., 2025).
                      - "v2": training-time prefix-conditioned RTC (arXiv:2512.05964).
            rtc_denoise_steps: Number of flow-matching denoising steps used under RTC.
            rtc_prefix_attention_schedule: Overlap decay profile used by V1 RTC ("exp" or "linear").
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._rtc_mode = rtc_mode
        self._rtc_denoise_steps = rtc_denoise_steps
        self._rtc_prefix_attention_schedule = rtc_prefix_attention_schedule

        if rtc_mode is None:
            if rtc_denoise_steps is not None:
                raise ValueError("rtc_denoise_steps requires rtc_mode ('v1' or 'v2')")
        else:
            if rtc_mode not in ("v1", "v2"):
                raise ValueError(f"Unsupported rtc_mode: {rtc_mode!r} (expected 'v1' or 'v2')")
            if not is_pytorch or not getattr(self._model.config, "pi05", False):
                raise ValueError(f"RTC {rtc_mode} requires a PyTorch pi0.5 checkpoint")
            if rtc_denoise_steps is None or rtc_denoise_steps < 1:
                raise ValueError("RTC denoising steps must be a positive integer")
            if rtc_mode == "v1":
                if rtc_prefix_attention_schedule not in ("exp", "linear"):
                    raise ValueError(
                        f"Unknown V1 RTC prefix attention schedule: {rtc_prefix_attention_schedule!r}"
                    )
            elif getattr(self._model.config, "rtc_training_max_delay", 0) <= 0:
                raise ValueError("V2 training-time RTC requires a model configured with rtc_training_max_delay > 0")

        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            if self._rtc_mode == "v1":
                # V1 computes autograd w.r.t. noisy actions only; keep model parameters frozen.
                self._model.requires_grad_(requires_grad=False)
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    def _validate_rtc_request(self, rtc_request: Any, expected_action_dim: int) -> tuple[np.ndarray, int]:
        if self._rtc_mode is None:
            raise ValueError("RTC input requires serve_policy.py --rtc")
        if not isinstance(rtc_request, dict):
            raise ValueError("RTC expects previous_actions and inference_delay")
        prefix = np.asarray(rtc_request.get("previous_actions"), dtype=np.float32)
        delay = rtc_request.get("inference_delay")
        if (
            prefix.ndim != 2
            or prefix.shape[1] != expected_action_dim
            or not np.isfinite(prefix).all()
            or type(delay) is not int
            or not 1 <= delay <= len(prefix) <= self._model.config.action_horizon
        ):
            raise ValueError(
                f"Invalid RTC prefix or inference delay (expected finite {expected_action_dim}D actions)"
            )
        if self._rtc_mode == "v2":
            max_delay = getattr(self._model.config, "rtc_training_max_delay", 0)
            if delay > max_delay:
                raise ValueError(
                    f"RTC V2 inference_delay ({delay}) exceeds model rtc_training_max_delay ({max_delay})"
                )
        return prefix, delay

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        rtc_request = inputs.pop("rtc", None)
        if "prefix_actions" in inputs or "prefix_delay" in inputs:
            if self._rtc_mode != "v2" or rtc_request is not None:
                raise ValueError("prefix_actions and prefix_delay require --rtc --rtc-version v2 without a legacy rtc payload")
            prefix = inputs.pop("prefix_actions", None)
            prefix_delay = inputs.pop("prefix_delay", None)
            if type(prefix_delay) is int and prefix_delay == 0 and (prefix is None or np.asarray(prefix).size == 0):
                rtc_request = None
            else:
                rtc_request = {"previous_actions": prefix, "inference_delay": prefix_delay}
        expected_action_dim = getattr(self._model.config, "action_loss_dim", None) or 7
        delay = None
        if rtc_request is not None:
            prefix, delay = self._validate_rtc_request(rtc_request, expected_action_dim)
            # V2 conditions strictly on the committed prefix [:delay] at t_i = 0;
            # V1 applies decaying guidance weights over the full provided overlap.
            inputs["actions"] = prefix[:delay] if self._rtc_mode == "v2" else prefix
        inputs = self._input_transform(inputs)
        if rtc_request is not None:
            # Apply the checkpoint's exact action normalization; model padding dims are handled downstream.
            transformed_prefix = inputs.pop("actions")[:, :expected_action_dim]
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if self._rtc_mode == "v2":
            sample_kwargs["num_steps"] = self._rtc_denoise_steps
            if rtc_request is not None:
                sample_kwargs["prefix_actions"] = torch.as_tensor(
                    transformed_prefix, dtype=torch.float32, device=self._pytorch_device
                )[None, ...]
                sample_kwargs["prefix_delay"] = delay
        elif self._rtc_mode == "v1" and rtc_request is not None:
            sample_kwargs["num_steps"] = self._rtc_denoise_steps
            sample_kwargs["rtc_prefix_attention_schedule"] = self._rtc_prefix_attention_schedule
            sample_kwargs["rtc_guidance"] = (
                torch.as_tensor(transformed_prefix, dtype=torch.float32, device=self._pytorch_device)[None, ...],
                delay,
            )

        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
