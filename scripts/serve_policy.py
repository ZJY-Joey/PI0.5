import dataclasses
import enum
import logging
from pathlib import Path
import socket
from typing import Literal

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name. For local UR10e weights this defaults to the saved metadata.pt name.
    config: str = ""
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str = tyro.MISSING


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
    # RTC version. Automatically choose v1/v2 for local UR10e weights, otherwise default to v2.
    rtc_version: _policy.RtcMode | None = None
    # Number of denoising steps when --rtc is enabled; defaults to policy_metadata["rtc_denoise_steps"] (or 6).
    rtc_denoise_steps: int | None = None
    # Overlap decay profile for V1 inference-time guided RTC ("exp" or "linear").
    rtc_prefix_attention_schedule: _policy.RtcPrefixAttentionSchedule = "exp"
    # Check a local UR10e checkpoint without loading tensor data or starting the server.
    check_only: bool = False
    # Prevent a task-specific launcher from switching to weights for a different task.
    ur10e_task: Literal["vegetable", "yellow_block"] | None = None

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


def _rtc_settings(args: Args, config: _config.TrainConfig) -> tuple[_policy.RtcMode | None, int | None]:
    if not args.rtc:
        return None, None
    trained = getattr(config.model, "rtc_training_max_delay", 0) > 0
    version = args.rtc_version or ("v1" if config.name.startswith("pi05_ur10e_") and not trained else "v2")
    if version == "v2" and not trained:
        raise ValueError(f"{config.name} has no training-time RTC (rtc_training_max_delay = 0). Use --rtc-version v1.")
    steps = _resolve_rtc_denoise_steps(args, config)
    if steps < 1:
        raise ValueError("RTC denoising steps must be positive")
    return version, steps


def resolve_checkpoint(args: Args) -> Args:
    """Preflight local UR10e checkpoints. Preserve explicit remote and upstream policy loading."""
    checkpoint = args.policy
    if (
        isinstance(checkpoint, Checkpoint)
        and "://" not in checkpoint.dir
        and (not checkpoint.config or checkpoint.config.startswith("pi05_ur10e_") or args.ur10e_task)
    ):
        root = Path(checkpoint.dir).expanduser()
        config = _policy_config.resolve_ur10e_checkpoint(root, name=checkpoint.config, task=args.ur10e_task)
        version, _ = _rtc_settings(args, config)
        return dataclasses.replace(args, policy=Checkpoint(config=config.name, dir=str(root)), rtc_version=version)
    if args.check_only or args.ur10e_task:
        raise ValueError("Checking a UR10e checkpoint requires policy:checkpoint --policy.dir LOCAL_DIR")
    if isinstance(checkpoint, Checkpoint) and not checkpoint.config:
        raise ValueError("Remote checkpoints require --policy.config")
    return args


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            config = _config.get_config(args.policy.config)
            rtc_mode, rtc_denoise_steps = _rtc_settings(args, config)
            if rtc_mode:
                config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
            return _policy_config.create_trained_policy(
                config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                rtc_mode=rtc_mode,
                rtc_denoise_steps=rtc_denoise_steps,
                rtc_prefix_attention_schedule=args.rtc_prefix_attention_schedule,
            )
        case Default():
            if args.rtc:
                raise ValueError("--rtc requires an explicit PyTorch pi0.5 checkpoint")
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def build_policy_metadata(args: Args, policy: _policy.Policy) -> dict | None:
    if not args.rtc:
        return policy.metadata
    assert isinstance(args.policy, Checkpoint)
    config = _config.get_config(args.policy.config)
    mode, steps = _rtc_settings(args, config)
    metadata = {
        **(policy.metadata or {}),
        "rtc": True,
        "rtc_mode": mode,
        "rtc_denoise_steps": steps,
    }
    if mode == "v1":
        metadata["rtc_prefix_attention_schedule"] = args.rtc_prefix_attention_schedule
    return metadata


def main(args: Args) -> None:
    try:
        args = resolve_checkpoint(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Checkpoint check failed: {exc}") from exc
    if args.check_only:
        assert isinstance(args.policy, Checkpoint)
        config = _config.get_config(args.policy.config)
        rank = config.pytorch_vlm_lora.rank if config.pytorch_vlm_lora else 0
        mode = args.rtc_version if args.rtc else "off"
        # The task launchers consume the first two fields before starting or replacing their panes.
        print(
            f"{config.name} {mode} lora_rank={rank} horizon={config.model.action_horizon} dataset={config.data.repo_id}"
        )
        return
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
