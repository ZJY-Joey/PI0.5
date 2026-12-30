import dataclasses
import enum
import logging
import os
from pathlib import Path
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi.training.recap import real as real_recap
from openpi.training.recap import sha256


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    # Enable Real-Time Chunking (RTC) for a PyTorch pi0.5 checkpoint.
    rtc: bool = False
    # UR10e servo ticks only. The trained action clock stays at 30 Hz.
    control_hz: int = 30
    # RTC inference implementation: "v2" (training-time prefix conditioning, default) or "v1" (inference-time guided).
    rtc_version: _policy.RtcMode = "v2"
    # Number of denoising steps when --rtc is enabled; defaults to policy_metadata["rtc_denoise_steps"] (or 6).
    rtc_denoise_steps: int | None = None
    # Overlap decay profile for V1 inference-time guided RTC ("exp" or "linear").
    rtc_prefix_attention_schedule: _policy.RtcPrefixAttentionSchedule = "exp"

    # Optional override for positive-conditioned RECAP-5.
    cfg_scale: float | None = None

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def _resolve_rtc_denoise_steps(args: Args, config: _config.TrainConfig) -> int:
    if args.rtc_denoise_steps is not None:
        return args.rtc_denoise_steps
    return int((config.policy_metadata or {}).get("rtc_denoise_steps", 6))


def _servo_metadata(args: Args, config) -> dict:
    if args.control_hz == 30:
        return {}
    if (args.control_hz != 60 or not args.rtc or args.rtc_version != "v2"
            or not config.name.startswith("pi05_ur10e_yellow_")
            or config.model.action_horizon != 50 or config.model.action_loss_dim != 7
            or config.model.rtc_training_max_delay < 5):
        raise ValueError("60 Hz requires a 50x7 yellow-block RTC v2 checkpoint trained for a 5-frame prefix")
    return dict(policy_control_hz=60, inference_hz=7, first_control_ticks=12,
                execution_horizon=6, native_action_hz=30, recording_hz=30,
                lead_ticks=[9, 10], prefix_frames=5, checkpoint_file="model.safetensors",
                rtc_training_max_delay=config.model.rtc_training_max_delay)


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            config = _config.get_config(args.policy.config)
            _servo_metadata(args, config)
            rtc_mode = None
            rtc_denoise_steps = None
            if args.rtc:
                if args.rtc_version == "v2" and getattr(config.model, "rtc_training_max_delay", 0) <= 0:
                    raise ValueError(
                        f"--rtc --rtc-version v2 requires a training-time RTC config (rtc_training_max_delay > 0), "
                        f"got {config.name}. Use --rtc-version v1 for inference-time guided RTC."
                    )
                rtc_mode = args.rtc_version
                rtc_denoise_steps = _resolve_rtc_denoise_steps(args, config)
                config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
            return _policy_config.create_trained_policy(
                config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                rtc_mode=rtc_mode,
                rtc_denoise_steps=rtc_denoise_steps,
                rtc_prefix_attention_schedule=args.rtc_prefix_attention_schedule,
                cfg_scale=args.cfg_scale,
            )
        case Default():
            if args.control_hz != 30:
                raise ValueError("A 60 Hz servo requires an explicit checkpoint")
            if args.cfg_scale is not None:
                raise ValueError("--cfg-scale requires a RECAP-5 checkpoint")
            if args.rtc:
                raise ValueError("--rtc requires an explicit PyTorch pi0.5 checkpoint")
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def build_policy_metadata(args: Args, policy: _policy.Policy) -> dict | None:
    if not args.rtc:
        return policy.metadata
    assert isinstance(args.policy, Checkpoint)
    config = _config.get_config(args.policy.config)
    metadata = {
        **(policy.metadata or {}),
        **_servo_metadata(args, config),
        "rtc": True,
        "rtc_mode": args.rtc_version,
        "rtc_denoise_steps": _resolve_rtc_denoise_steps(args, config),
    }
    if config.name.startswith("pi05_ur10e_yellow_"):
        checkpoint = Path(args.policy.dir).resolve()
        metadata.update(training_config=config.name, checkpoint_dir=str(checkpoint))
        if config.name == real_recap.CONFIG:
            metadata["default_advantage"] = "positive"
        if os.environ.get("PI05_RECAP_DIR"):
            asset = config.data.assets.asset_id or config.data.repo_id
            metadata.update(
                model_sha256=sha256(checkpoint / "model.safetensors"),
                norm_stats_sha256=sha256(checkpoint / "assets" / asset / "norm_stats.json"),
            )
    if args.rtc_version == "v1":
        metadata["rtc_prefix_attention_schedule"] = args.rtc_prefix_attention_schedule
    return metadata


def main(args: Args) -> None:
    # The offline predictor also uses create_policy, without the WebSocket server dependency.
    from openpi.serving import websocket_policy_server  # noqa: PLC0415

    policy = create_policy(args)
    policy_metadata = build_policy_metadata(args, policy)

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
