"""Run with python -m experiments.ur10e_vegetable from the repository root."""

from experiments import ur10e
from openpi.training.configs.ur10e import vegetable

if __name__ == "__main__":
    ur10e.main(vegetable.get_configs())
