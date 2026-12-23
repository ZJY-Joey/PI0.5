"""Run with python -m experiments.ur10e_yellow_block from the repository root."""

from experiments import ur10e
from openpi.training.configs.ur10e import yellow_block

if __name__ == "__main__":
    ur10e.main(yellow_block.get_configs())
