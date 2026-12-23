"""Exercise the task launchers without entering training or accessing robot data."""

from pathlib import Path
import runpy
import sys

import pytest

from experiments import ur10e
from openpi.training.configs.ur10e import vegetable
from openpi.training.configs.ur10e import yellow_block


@pytest.mark.parametrize("task", [vegetable, yellow_block])
def test_list_task_presets(task, monkeypatch, capsys):
    module = "experiments.ur10e_" + task.__name__.split(".")[-1]
    monkeypatch.setattr(sys, "argv", [module, "list"])
    runpy.run_module(module, run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        f"{cfg.name}\t{cfg.data.repo_id}\t{cfg.num_train_steps}" for cfg in task.get_configs()
    ]


@pytest.mark.parametrize("task", [vegetable, yellow_block])
def test_launch_commands(task, monkeypatch):
    presets = task.get_configs()
    name = presets[0].name
    calls = []
    monkeypatch.setattr(ur10e.os, "execv", lambda executable, argv: calls.append((executable, argv)))
    flags = ["--exp-name", "example", "--pytorch-weight-path", "path with spaces", "--no-wandb-enabled"]
    for args in (["stats", name], ["train", name, *flags]):
        monkeypatch.setattr(sys, "argv", ["launcher", *args])
        ur10e.main(presets)
    scripts = Path(__file__).parent
    assert calls == [
        (sys.executable, [sys.executable, str(scripts / "compute_norm_stats.py"), "--config-name", name]),
        (sys.executable, [sys.executable, str(scripts / "train_pytorch.py"), name, *flags]),
    ]


def test_cannot_start_other_task(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["launcher", "train", "pi05_ur10e_yellow_v3_mix"])
    monkeypatch.setattr(ur10e.os, "execv", lambda *_: pytest.fail("Unexpected training launch"))
    with pytest.raises(SystemExit) as exc:
        ur10e.main(vegetable.get_configs())
    assert exc.value.code == 2
