"""Exercise the task launchers without entering training or accessing robot data."""

import dataclasses
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import safetensors.torch
import torch
import tyro

from experiments import ur10e
from openpi.models import pi0_config
from openpi.models_pytorch.lora import LoRALinear
from openpi.shared import normalize
from openpi.training import config
from openpi.training.configs.ur10e import vegetable
from openpi.training.configs.ur10e import yellow_block
from scripts import serve_policy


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


def _tiny_policy(cfg):
    linear = torch.nn.Linear(3, 2)
    lora = cfg.pytorch_vlm_lora
    layer = linear if lora is None else LoRALinear(linear, lora.rank, lora.alpha, lora.dropout)
    # Match the shared tensors in PaliGemma without constructing a full model in CI.
    return torch.nn.ModuleDict({"projection": layer, "tied": layer})


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(pi0_config.Pi0Config, "create_pytorch", lambda self, cfg: _tiny_policy(cfg))

    def write(name):
        cfg = dataclasses.replace(config.get_config(name), exp_name="test")
        torch.save({"config": dataclasses.asdict(cfg)}, tmp_path / "metadata.pt")
        safetensors.torch.save_model(_tiny_policy(cfg), tmp_path / "model.safetensors")
        stats = normalize.exact_statistics(np.arange(21).reshape(3, 7))
        normalize.save(tmp_path / "assets" / cfg.data.repo_id, {"state": stats, "actions": stats})
        return serve_policy.Args(rtc=True, policy=serve_policy.Checkpoint(dir=str(tmp_path)))

    return write


@pytest.mark.parametrize("preset", [*vegetable.get_configs(), *yellow_block.get_configs()], ids=lambda cfg: cfg.name)
def test_infer_saved_config_and_rtc(checkpoint, preset):
    args = serve_policy.resolve_checkpoint(checkpoint(preset.name))
    assert args.policy.config == preset.name
    assert args.rtc_version == ("v2" if preset.model.rtc_training_max_delay else "v1")
    loaded = preset.model.load_pytorch(preset, str(Path(args.policy.dir) / "model.safetensors"))
    assert isinstance(loaded["projection"], LoRALinear) == (preset.pytorch_vlm_lora is not None)


def test_check_only_does_not_serve(checkpoint, monkeypatch, capsys):
    name = "pi05_ur10e_yellow_v3_mix"
    root = checkpoint(name).policy.dir
    monkeypatch.setattr(serve_policy, "create_policy", lambda *_: pytest.fail("Model loading must not run"))
    args = tyro.cli(
        serve_policy.Args,
        args=["--rtc", "--check-only", "--ur10e-task", "yellow_block", "policy:checkpoint", "--policy.dir", root],
    )
    serve_policy.main(args)
    assert capsys.readouterr().out.startswith(f"{name} v2 lora_rank=16 ")


def test_checkpoint_mismatch_errors(checkpoint):
    args = checkpoint("pi05_ur10e_vegetable_stage1_action_expert")
    with pytest.raises(ValueError, match="task yellow_block"):
        serve_policy.resolve_checkpoint(dataclasses.replace(args, ur10e_task="yellow_block"))
    with pytest.raises(ValueError, match="no training-time RTC"):
        serve_policy.resolve_checkpoint(dataclasses.replace(args, rtc_version="v2"))
    args.policy.config = "pi05_ur10e_vegetable_v3_vlm_lora"
    with pytest.raises(ValueError, match=r"metadata\.pt specifies"):
        serve_policy.resolve_checkpoint(args)


def test_without_metadata_requires_explicit_config(checkpoint, tmp_path):
    name = "pi05_ur10e_vegetable_stage1_action_expert"
    args = checkpoint(name)
    (tmp_path / "metadata.pt").rename(tmp_path / "saved-metadata.pt")
    with pytest.raises(ValueError, match=r"Missing metadata\.pt"):
        serve_policy.resolve_checkpoint(args)
    args.policy.config = name
    assert serve_policy.resolve_checkpoint(args).rtc_version == "v1"
    (tmp_path / "metadata.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="Cannot safely read"):
        serve_policy.resolve_checkpoint(args)


def test_dense_lora_and_dimension_mismatch(checkpoint, tmp_path):
    args = checkpoint("pi05_ur10e_yellow_v3_sim")
    dense = config.get_config("pi05_ur10e_vegetable_stage1_action_expert")
    safetensors.torch.save_model(_tiny_policy(dense), tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="LoRA adapters"):
        serve_policy.resolve_checkpoint(args)
    wrong_rank = dataclasses.replace(dense, pytorch_vlm_lora=config.PytorchVlmLoraConfig(rank=8))
    safetensors.torch.save_model(_tiny_policy(wrong_rank), tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="shape"):
        serve_policy.resolve_checkpoint(args)


def test_reject_missing_and_wrong_normalization(checkpoint, tmp_path):
    name = "pi05_ur10e_yellow_v3_mix"
    args = checkpoint(name)
    directory = tmp_path / "assets" / config.get_config(name).data.repo_id
    (directory / "norm_stats.json").rename(directory / "old-stats.json")
    with pytest.raises(FileNotFoundError, match="Norm stats"):
        serve_policy.resolve_checkpoint(args)
    stats = normalize.exact_statistics(np.ones((2, 6)))
    normalize.save(directory, {"state": stats, "actions": stats})
    with pytest.raises(ValueError, match="7 finite values"):
        serve_policy.resolve_checkpoint(args)


def test_checkpoint_inference_options_and_original_cli(checkpoint):
    name = "pi05_ur10e_yellow_v3_mix"
    root = checkpoint(name).policy.dir
    args = tyro.cli(
        serve_policy.Args,
        args=["--rtc", "--rtc-version", "v1", "policy:checkpoint", "--policy.config", name, "--policy.dir", root],
    )
    assert serve_policy.resolve_checkpoint(args).rtc_version == "v1"
    with pytest.raises(ValueError, match="denoising steps"):
        serve_policy.resolve_checkpoint(dataclasses.replace(args, rtc_denoise_steps=0))
    remote = serve_policy.Args(policy=serve_policy.Checkpoint("pi05_libero", "gs://example/weights"))
    assert serve_policy.resolve_checkpoint(remote) is remote
    with pytest.raises(ValueError, match="LOCAL_DIR"):
        serve_policy.resolve_checkpoint(dataclasses.replace(remote, check_only=True))


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [("model", "action_horizon", 10), ("data", "repo_id", "wrong/train"), ("pytorch_vlm_lora", "alpha", 8.0)],
)
def test_preflight_rejects_incompatible_metadata(checkpoint, tmp_path, section, field, bad_value):
    name = "pi05_ur10e_yellow_v3_mix"
    args = checkpoint(name)
    saved = dataclasses.asdict(dataclasses.replace(config.get_config(name), exp_name="test"))
    saved[section][field] = bad_value
    torch.save({"config": saved}, tmp_path / "metadata.pt")
    with pytest.raises(ValueError, match="metadata mismatch"):
        serve_policy.resolve_checkpoint(args)
