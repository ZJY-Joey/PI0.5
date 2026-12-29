"""Immutable run settings and shared atomic file operations."""

from contextlib import contextmanager
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
import json
import os
from pathlib import Path
import shutil
import tempfile

import yaml

RTC_LEAD = 6  # 200 ms at 30 Hz, less than either supported block length.


# The slot launcher selects the previously validated field profile explicitly.
# Keep the standard ceiling for all other Stage 2 invocations.
_SLOT_RECAP5 = os.environ.get("OPENPI_UR10E_SLOT_PROFILE") == "recap5"


@dataclass(frozen=True)
class SafetyConfig:
    """Per-waypoint limits for the active Stage 2 profile."""

    max_step_m: float = 0.030 if _SLOT_RECAP5 else 0.005
    max_step_rad: float = 0.08 if _SLOT_RECAP5 else 0.05
    deviation_abort_threshold: float = 0.25
    workspace: tuple[tuple[float, float], ...] | None = None
    violation: str = "fallback_to_vla"


@dataclass(frozen=True)
class RewardConfig:
    success: str = "s"
    failure: str = "f"
    critical: str = "c"
    discard: str = "d"
    intervene: str = " "
    stop: str = "\x1b"


@dataclass(frozen=True)
class BufferConfig:
    buffer_capacity: int = 100_000
    sampling_strategy: str = "rlpd_50_50"
    demo_ratio: float = 0.5
    subsample_stride: int = 2
    stationary_epsilon: float = 1e-4
    exclude_mixed_source_windows: bool = True
    min_warmup_episodes: int = 10


@dataclass(frozen=True)
class RuntimeConfig:
    vla_action_horizon: int = 50
    denoise_steps: int = 10
    rtc: bool = False
    checkpoint_every: int = 5


@dataclass(frozen=True)
class Stage2Config(BufferConfig, RuntimeConfig):
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    utd_ratio: int = 5
    num_qs: int = 2
    policy_delay: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    ref_action_dropout: float = 0.5
    mlp_hidden_dim: int = 256
    mlp_num_layers: int = 2
    z_rl_dim: int = 2048
    proprio_dim: int = 7
    action_dim: int = 7
    chunk_length: int = 10
    actor_mode: str = "zero_init_residual"
    input_fusion: str = "branch_proj"
    residual_limit: float = 0.05
    bc_weight: float = 1.0
    exploration_std: float = 0.03
    target_noise_sigma: float = 0.05
    target_noise_clip: float = 0.1
    grad_clip: float = 10.0
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self):
        if (self.proprio_dim, self.action_dim, self.vla_action_horizon) != (7, 7, 50) or self.chunk_length not in (
            10,
            20,
        ):
            raise ValueError("expected UR10e 7D, H50 and C10/20")
        if self.actor_mode not in ("zero_init_residual", "full_output") or self.input_fusion not in (
            "branch_proj",
            "concat_ln",
        ):
            raise ValueError("unknown actor or fusion")
        if self.sampling_strategy not in ("rlpd_50_50", "stratified", "uniform") or self.demo_ratio != 0.5:
            raise ValueError("invalid replay settings")
        if (
            self.num_qs < 2
            or min(
                self.batch_size,
                self.utd_ratio,
                self.policy_delay,
                self.subsample_stride,
                self.buffer_capacity,
                self.checkpoint_every,
                self.denoise_steps,
            )
            <= 0
        ):
            raise ValueError("invalid counts")
        if not 0 < self.residual_limit <= 0.25 or not 0 <= self.ref_action_dropout <= 1:
            raise ValueError("invalid residual or dropout")
        json.dumps(asdict(self), allow_nan=False)

    def manifest(self):
        values = asdict(self)
        defaults = asdict(Stage2Config())
        return {"config": values, "overrides": {k: v for k, v in values.items() if v != defaults[k]}}

    def save(self, path):
        with atomic_file(path) as f:
            f.write(
                (
                    yaml.safe_dump(self.manifest())
                    if Path(path).suffix in (".yaml", ".yml")
                    else json.dumps(self.manifest(), indent=2)
                ).encode()
            )

    @classmethod
    def load(cls, path):
        loader = json.loads if Path(path).suffix == ".json" else yaml.safe_load
        values = loader(Path(path).read_text())["config"]
        safety = values.pop("safety")
        if safety["workspace"] is not None:
            safety["workspace"] = tuple(map(tuple, safety["workspace"]))
        reward = RewardConfig(**values.pop("reward"))
        return cls(**values, safety=SafetyConfig(**safety), reward=reward)


def check_disk(path, *, external=False):
    parent = Path(path).resolve()
    while not parent.exists():
        parent = parent.parent
    if external and parent.stat().st_dev == Path("/").stat().st_dev:
        raise OSError("choose a mounted data disk outside /")
    if shutil.disk_usage(parent).free < 10 * 2**30:
        raise OSError("less than 10 GiB free")


@contextmanager
def atomic_file(path):
    path = Path(path)
    check_disk(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
