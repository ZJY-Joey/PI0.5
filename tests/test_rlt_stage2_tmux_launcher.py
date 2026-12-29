"""Launcher contract tests. All device endpoints and tmux operations are doubles."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from examples.ur10e_capture.ur_capture import rlt_dashboard
from examples.ur10e_capture.ur_capture.rlt_dashboard import ready_to_start
from openpi.rlt.config import PROMPT
from openpi.rlt.config import sha
from openpi.rlt.stage2.config import Stage2Config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/ur10e_slot/start_rlt_tmux.sh"
SESSION = "ur10e_rlt_slot"


def write(path, text="", *, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)
    return path


@pytest.fixture
def config(tmp_path):
    base = tmp_path / "黄块 测试 ' $HOME"
    rlt, vla, run = base / "stage 1", base / "VLA", base / "新 训练"
    encoder = write(rlt / "rl_token_encoder.pt", "encoder")
    split = write(rlt / "split.json", "{}")
    contract = {"prompt": PROMPT, "route": "B", "encoder_sha256": sha(encoder), "split_sha256": sha(split)}
    write(rlt / "contract.json", json.dumps(contract))
    write(vla / "model.safetensors")
    write(vla / "assets/test/train/norm_stats.json")
    write(base / "cache/big_vision/paligemma_tokenizer.model")
    tools = tmp_path / "bin"
    write(tools / "ss", '#!/bin/bash\nif [[ "$*" == *":${BUSY:-none}" ]]; then echo busy; fi\n', executable=True)
    write(
        tools / "tmux",
        """#!/bin/bash
set -eu
case "$1" in
    has-session) [[ "$3" == "=${EXISTS:-none}" ]] ;;
    show-options) [[ "$4" == ur10e_rlt_slot ]]; echo "$OWNER" ;;
    list-panes) printf '%%1\\n%%2\\n%%3\\n%%4\\n' ;;
    display-message) if [[ -f "$LOG.$4" ]]; then echo 1; else echo 0; fi ;;
    send-keys)
        echo "$*" >> "$LOG"
        touch "$LOG.$3"
        if [[ $3 == %3 && -n ${SAVE:-} ]]; then
            mkdir -p "$RUN_DIR/checkpoints"
            echo saved > "$RUN_DIR/checkpoints/latest.pt"
        fi ;;
    kill-session) echo "$*" >> "$LOG" ;;
    *) echo "unexpected tmux operation $*" >&2; exit 2 ;;
esac
""",
        executable=True,
    )
    for relative in ("teleop/scripts/start_camera_service.sh", "teleop/scripts/start_gello_to_ur.sh"):
        write(base / relative, "#!/bin/sh\nexit 99\n", executable=True)
    # Simulate separate fast and model installations, never activate ROS or connect to hardware.
    write(base / "conda/envs/fast/bin/python", "#!/bin/bash\n[[ $1 == -B && $2 == -c ]]\n", executable=True)
    bootstrap = """import sys
from unittest.mock import patch
import importlib.util
real = importlib.util.find_spec
def available(mod):
    return True if mod in ('safetensors','transformers') else real(mod)
with patch("openpi.rlt.stage2.config.check_disk") as disk, patch("importlib.util.find_spec", available):
    sys.argv.pop(0)
    exec(sys.argv[0])
    disk.assert_called_once_with(out, external=True)
"""
    write(
        base / "model/bin/python",
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} -B -c {shlex.quote(bootstrap)} "${{@:3}}"\n',
        executable=True,
    )
    return {
        "HOME": str(tmp_path),
        "OPENPI_UR10E_SLOT_PROFILE": os.environ.get("OPENPI_UR10E_SLOT_PROFILE", ""),
        "PATH": f"{tools}:{os.environ['PATH']}",
        "RLT_DIR": str(rlt),
        "VLA_DIR": str(vla),
        "RUN_DIR": str(run),
        "PI05_CONDA_SH": str(write(base / "conda/etc/profile.d/conda.sh", "exit 99")),
        "PI05_ROS_SETUP": str(write(base / "setup.bash", "exit 99")),
        "TELEOP_ROOT": str(base / "teleop"),
        "UV_PROJECT_ENVIRONMENT": str(base / "model"),
        "OPENPI_DATA_HOME": str(base / "cache"),
        "CUDA_VISIBLE_DEVICES": "",
        "LOG": str(tmp_path / "actions"),
    }


def invoke(config, *args, ok=True):
    result = subprocess.run(
        [SCRIPT, *args], check=False, env=config, cwd=ROOT, text=True, capture_output=True, timeout=15
    )
    assert (result.returncode == 0) == ok, result.stdout + result.stderr
    return result.stdout if ok else result.stderr


def inventory(config):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in Path(config["HOME"]).rglob("*")}


def checkpoint(config, *, rtc=False):
    run = Path(config["RUN_DIR"])
    identity = sha(Path(config["RLT_DIR"]) / "contract.json")
    cfg = Stage2Config(exploration_std=0.0, rtc=rtc)
    write(run / "contract.sha256", identity)
    write(run / "manifest.json", json.dumps(cfg.manifest()))
    state = {
        "identity": identity,
        "config": asdict(cfg),
        "step": 0,
        "actor": {"x": torch.zeros(1)},
        "episodes": 0,
        "journal_sha": hashlib.sha256(b"[]").hexdigest(),
        "demo_sha": None,
        "rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": None,
        "device_rng": None,
        "ready": False,
        "actor_updates": 0,
        "total": 0,
        "critic": {},
        "target": {},
        "actor_opt": {},
        "critic_opt": {},
    }
    file = run / "checkpoints/ckpt_ep000000.pt"
    file.parent.mkdir(exist_ok=True)
    torch.save(state, file)
    if not file.with_name("latest.pt").exists():
        file.with_name("latest.pt").symlink_to(file.name)
    return file


def test_baseline_and_help(config):
    subprocess.run(["bash", "-n", SCRIPT], check=True)
    blob = subprocess.check_output(["git", "hash-object", SCRIPT.with_name("start_tmux.sh")], text=True)
    assert blob.strip() == "cab34581d71fd2832f005cc43de4851607601e2b"
    help_text = invoke(config, "--help")
    for flag in (
        "rlt-dir",
        "vla-dir",
        "run-dir",
        "demo-buffer",
        "resume",
        "eval-rtc",
        "actor-weights",
        "chunk-length",
        "port",
        "viz-port",
        "robot-ip",
        "workspace",
        "prompt",
        "detach",
        "print-plan",
        "quit",
        "check",
    ):
        assert f"--{flag}" in help_text


def test_check_read_only(config):
    demo = Path(config["HOME"]) / "示范 220.npz"
    np.savez(demo, identity=sha(Path(config["RLT_DIR"]) / "contract.json"), action=np.zeros((2, 10, 7)))
    before = inventory(config)
    assert "预检通过" in invoke(config, "--demo-buffer", demo, "--check")
    assert not Path(config["RUN_DIR"]).exists()
    assert inventory(config) == before


def test_resume_and_eval_check(config):
    ckpt = checkpoint(config)
    before = inventory(config)
    invoke(config, "--resume", "--check")
    invoke(config, "--eval-rtc", "--check")
    invoke(config, "--resume", ckpt, "--chunk-length", "20", "--check", ok=False)
    invoke(config, "--resume", Path(config["HOME"]) / "other.pt", "--check", ok=False)
    assert inventory(config) == before
    write(ckpt, "bad checkpoint")
    invoke(config, "--resume", "--check", ok=False)


@pytest.mark.parametrize(
    "args",
    [
        ("--resume",),
        ("--eval-rtc", "--resume"),
        ("--eval-rtc", "--train-rtc"),
        ("--actor-weights", "x"),
        ("--chunk-length", "12"),
        ("--port", "8023"),
        ("--port", "8090"),
        ("--prompt", "wrong"),
        ("--demo-buffer", "absent.npz"),
        ("--workspace", "0", "1", "2", "1", "0", "1"),
        ("--workspace", "nan", "1", "0", "1", "0", "1"),
    ],
)
def test_reject_invalid(config, args):
    before = inventory(config)
    invoke(config, "--check", *args, ok=False)
    assert inventory(config) == before


def test_conflicts_and_missing_paths(config):
    assert "8023" in invoke(dict(config, BUSY="8023"), "--check", ok=False)
    assert "pi05-ur10e-slot" in invoke(dict(config, EXISTS="pi05-ur10e-slot"), "--check", ok=False)
    assert "缺少" in invoke(dict(config, RLT_DIR=""), "--check", ok=False)
    (Path(config["RLT_DIR"]) / "split.json").unlink()
    assert "split.json" in invoke(config, "--check", ok=False)


def plan(config, *args):
    before = inventory(config)
    result = invoke(config, "--print-plan", *args)
    assert inventory(config) == before
    panes = {}
    for role in ("rollout", "model", "backend", "camera"):
        result, entry = result.rsplit(f"\n[{role}] ", 1)
        panes[role] = shlex.split(entry)
    assert panes["camera"][-1].endswith("/start_camera_service.sh")
    assert panes["backend"][-1].endswith("/start_ur10e_backend.sh")
    assert "PI05_SLOT_HOMING=1" in " ".join(panes["backend"])
    assert 'PI05_RLT_PREFLIGHT_IP="$ROBOT_IP"' in " ".join(panes["backend"])
    assert 'export no_proxy NO_PROXY="$no_proxy"' in " ".join(panes["rollout"])
    model = panes["model"]
    assert model[model.index("--vla-dir") + 1] == config["VLA_DIR"]
    assert model[model.index("--rlt-dir") + 1] == config["RLT_DIR"]
    return model, panes["rollout"]


def test_train_plan_and_each_round(config, tmp_path):
    model, client = plan(
        config,
        "--port",
        "8877",
        "--viz-port",
        "8111",
        "--robot-ip",
        "192.168.56.3",
        "--workspace",
        "-1",
        "1",
        "-1",
        "1",
        "-1",
        "1",
        "--demo-buffer",
        "demo.npz",
        "--detach",
    )
    assert model[-4:-1] == ["--mode", "episode_barrier", "--demo-buffer"]
    assert "8111" in model
    assert "8877" in model
    assert "8877" in client
    assert "--rtc" not in model
    assert "--resume" not in model
    assert "--execute" in client
    assert "--workspace" in client
    assert "192.168.56.3" in client
    assert client[client.index("rollout") - 1] == "scripts/rlt_stage2_actor.py"
    # Drive the actual per-round adapter against a fake CLI and init.sh, with no device imports.
    write(tmp_path / "examples/ur10e_capture/init.sh", "#!/bin/sh\necho homed\n", executable=True)
    write(tmp_path / "scripts/rlt_stage2_actor.py", 'while input("start") != "q": print("episode")\n')
    code = client[client.index("python") + 2]
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, "scripts/rlt_stage2_actor.py", "rollout", "--execute"],
        cwd=tmp_path,
        input="\n\n\n\nq\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("homed") == result.stdout.count("episode") == 2


def test_train_rtc_plan_and_resume_isolation(config):
    model, client = plan(config, "--train-rtc")
    assert "--train-rtc" in model
    assert "--train-rtc" in client
    assert "episode_barrier" in model
    assert "rollout" in client
    assert "--rtc" not in model
    assert "--actor-weights" not in model
    assert "预检通过" in invoke(config, "--train-rtc", "--check")
    ckpt = checkpoint(config, rtc=True)
    model, client = plan(config, "--train-rtc", "--resume")
    assert str(ckpt) in model
    assert "--train-rtc" in client
    invoke(config, "--train-rtc", "--resume", "--check")
    invoke(config, "--resume", "--check", ok=False)
    invoke(config, "--eval-rtc", "--check")
    checkpoint(config)
    invoke(config, "--train-rtc", "--resume", "--check", ok=False)


def test_resume_plan(config):
    ckpt = checkpoint(config)
    model, client = plan(config, "--resume")
    assert model[-2:] == ["--resume", str(ckpt)]
    assert "episode_barrier" in model
    assert "rollout" in client


def test_eval_plan(config):
    run = Path(config["RUN_DIR"])
    model, client = plan(
        dict(config, DEMO_BUFFER="should not appear"),
        "--eval-rtc",
        "--chunk-length",
        "20",
        "--actor-weights",
        run / "actor_latest.pt",
    )
    assert model[-5:] == ["--mode", "serve", "--actor-weights", str(run / "actor_latest.pt"), "--rtc"]
    isolated = Path(model[model.index("--run-dir") + 1])
    assert isolated.parent == run.parent
    assert isolated != run
    assert not {"--demo-buffer", "--resume", "episode_barrier"}.intersection(model)
    assert "examples/ur10e_basket/manual_chunk_ur10e.py" in client
    assert {"robot", "--direct", "--rtc", "--init-first"} <= set(client)
    assert client[client.index("--execute-steps") + 1] == "20"
    assert client[client.index("--prompt") + 1] == PROMPT
    assert "--execute" not in client
    default, _ = plan(config, "--eval-rtc", "--actor-weights")
    assert default[-2] == str(run / "checkpoints/latest.pt")


def test_quit_owned_only(config):
    log = Path(config["LOG"])
    invoke(dict(config, EXISTS="pi05-ur10e-slot"), "--quit")
    invoke(dict(config, EXISTS=SESSION, OWNER=""), "--quit", ok=False)
    assert not log.exists()
    panes = {"camera": "%1", "backend": "%2", "model": "%3", "rollout": "%4"}
    owner = {"script": str(SCRIPT), "panes": panes, "train": config["RUN_DIR"], "initial": None}
    config.update(EXISTS=SESSION, OWNER=json.dumps(owner))
    invoke(config, "--quit", ok=False)
    assert "kill-session" not in log.read_text()
    for marker in log.parent.glob("actions.*"):
        marker.unlink()
    invoke(dict(config, SAVE="yes"), "--quit")
    assert log.read_text().splitlines()[-5:] == [
        "send-keys -t %4 C-c",
        "send-keys -t %2 C-c",
        "send-keys -t %3 C-c",
        "send-keys -t %1 C-c",
        "kill-session -t =ur10e_rlt_slot",
    ]
    assert "pi05-ur10e-slot" not in log.read_text()


def test_reject_overwrite_and_wrong_run(config):
    ckpt = checkpoint(config)
    assert "--resume" in invoke(config, "--check", ok=False)
    write(ckpt.parents[1] / "contract.sha256", "different run")
    before = inventory(config)
    assert "续训目录" in invoke(config, "--resume", ckpt, "--check", ok=False)
    assert inventory(config) == before


def test_quit_eval_does_not_require_checkpoint(config):
    panes = {"camera": "%1", "backend": "%2", "model": "%3", "rollout": "%4"}
    owner = {"script": str(SCRIPT), "panes": panes, "train": None, "initial": None}
    config.update(EXISTS=SESSION, OWNER=json.dumps(owner))
    invoke(config, "--quit")
    assert Path(config["LOG"]).read_text().endswith("kill-session -t =ur10e_rlt_slot\n")
    assert not Path(config["RUN_DIR"]).exists()


def test_dashboard_idle_does_not_stop_or_prompt(monkeypatch):
    send = Mock()
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected prompt"))
    ready_to_start("robot", Mock(return_value=SimpleNamespace(running=False)), send)
    send.assert_not_called()


@pytest.mark.parametrize("change", [{"remote": False}, {"program_state": "other"}, {"safetymode": "FAULT"}])
def test_dashboard_changed_does_not_stop(monkeypatch, change):
    state = {"running": True, "remote": True, "program_state": "old", "robotmode": "RUNNING", "safetymode": "NORMAL"}
    query = Mock(side_effect=[SimpleNamespace(**state), SimpleNamespace(**(state | change))])
    send = Mock()
    monkeypatch.setattr("builtins.input", lambda _: "stop")
    with pytest.raises(RuntimeError, match="状态有变化"):
        ready_to_start("robot", query, send)
    send.assert_not_called()


@pytest.mark.parametrize("stopped", [True, False])
def test_dashboard_waits_for_stopped_program(monkeypatch, stopped):
    active = SimpleNamespace(running=True, remote=True, program_state="old", robotmode="RUNNING", safetymode="NORMAL")
    query = (
        Mock(side_effect=[active, active, active, SimpleNamespace(running=False)])
        if stopped
        else Mock(return_value=active)
    )
    send = Mock(return_value=("", {"stop": "Stopping program"}))
    monkeypatch.setattr("builtins.input", lambda _: "stop")
    monkeypatch.setattr("examples.ur10e_capture.ur_capture.rlt_dashboard.time.sleep", lambda _: None)
    if stopped:
        ready_to_start("robot", query, send)
        assert query.call_count == 4
    else:
        with pytest.raises(RuntimeError, match="未确认"):
            ready_to_start("robot", query, send)
    send.assert_called_once_with("robot", 29999, 2, ["stop"])


@pytest.mark.parametrize("fault", [None, "playing", "occupied", "changed", "timeout", "already_stopped"])
def test_rlt_auto_stop(monkeypatch, fault):
    state = SimpleNamespace(
        running=True,
        remote=True,
        robotmode="RUNNING",
        safetymode="NORMAL",
        program_state="PLAYING test.urp" if fault == "playing" else "STOPPED test.urp",
    )
    changed = SimpleNamespace(**vars(state))
    if fault == "changed":
        changed.program_state = "STOPPED other.urp"
    if fault == "already_stopped":
        changed.running = False
    status = Mock(side_effect=[state, changed, state, SimpleNamespace(running=False)])
    if fault == "timeout":
        status = Mock(return_value=state)
    send = Mock(return_value=("", {"stop": "Stopped"}))
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected prompt"))
    monkeypatch.setattr(rlt_dashboard.time, "sleep", lambda _: None)
    monkeypatch.setattr(rlt_dashboard, "check_idle", Mock())
    monkeypatch.setattr(
        rlt_dashboard.subprocess,
        "check_output",
        Mock(return_value="0 0 local:1234 robot:30004" if fault == "occupied" else ""),
    )
    if fault in (None, "already_stopped"):
        ready_to_start("robot", status, send, auto_stop=True)
    else:
        with pytest.raises(RuntimeError):
            ready_to_start("robot", status, send, auto_stop=True)
    if fault in (None, "timeout"):
        send.assert_called_once_with("robot", 29999, 2, ["stop"])
    else:
        send.assert_not_called()


@pytest.mark.parametrize("fault", [None, "stale", "motion", "target", "nan"])
def test_rlt_requires_fresh_stationary_feedback(monkeypatch, fault):
    reader = Mock()
    reader.getTimestamp.side_effect = [0] * 6 if fault == "stale" else list(range(6))
    reader.getActualQd.return_value = [0.01 if fault == "motion" else 0.0] * 6
    reader.getTargetQd.return_value = [0.02 if fault == "target" else 0.0] * 6
    if fault == "nan":
        reader.getTargetQd.return_value[0] = float("nan")
    monkeypatch.setattr(rlt_dashboard.time, "sleep", lambda _: None)
    if fault:
        with pytest.raises(RuntimeError):
            rlt_dashboard.check_still(reader)
    else:
        rlt_dashboard.check_still(reader)
