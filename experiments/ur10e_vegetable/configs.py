"""Shared training budget and the three UR10e adaptation strategies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    peak_lr: float
    rank: int = 0
    alpha: int = 0


CONFIGS = {
    "action_expert": Experiment(5e-5),
    "lora_qv": Experiment(1e-4, rank=16, alpha=16),
    "full": Experiment(2e-5),
}
BATCH = 16
STEPS = 10_000


def learning_rate(step: int, peak: float) -> float:
    """One-based updates: 500 warmup, 7500 stable, 2000 quadratic decay."""
    if step <= 500:
        return peak * step / 500
    if step <= 8000:
        return peak
    return peak * ((STEPS - step) / 2000) ** 2
