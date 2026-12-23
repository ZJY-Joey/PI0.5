"""Test the two tmux launchers with an isolated PATH and no running services."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _make_stub(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o700)


@pytest.fixture
def launcher(tmp_path):
    # Only these utilities are real. No tmux, dashboard, robot or network calls can escape the fixture.
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("dirname", "awk", "seq"):
        (tools / name).symlink_to(shutil.which(name))
    for name in ("sleep", "python3", "bash", "env"):
        _make_stub(tools / name, 'printf "%s\\n" "${0##*/} $*" >> "$TRACE"\n')
    _make_stub(tools / "ss", "if [[ $BUSY == 1 ]]; then echo busy; fi\n")
    _make_stub(
        tools / "tmux",
        r"""
printf 'tmux %s\n' "$*" >> "$TRACE"
case "$1" in
    has-session) [[ $EXISTS == 1 ]] ;;
    new-session) echo %0 ;;
    split-window) echo %1 ;;
    list-panes) printf '%%1|1|OpenPI RTC V2\n%%2|0|双相机\n%%3|UR10e backend\n%%4|OpenPI RTC V2\n' ;;
    display-message) echo test-session ;;
esac
""",
    )
    checkpoint = tmp_path / "test checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").touch()
    trace = tmp_path / "trace"
    # Copy only launch scripts. The sandbox has no access to the real run-python or robot programs.
    repo = tmp_path / "repo"
    for path in ("ur10e_basket/start_tmux.sh", "ur10e_slot/start_tmux.sh", "ur10e_common/tmux.sh"):
        dest = repo / "examples" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "examples" / path, dest)
    _make_stub(
        repo / "run-python",
        r"""
printf 'check %s\n' "$*" >> "$TRACE"
[[ $1 == scripts/serve_policy.py && $* == *"--check-only"* ]] || exit 2
[[ ${BAD_CHECKPOINT:-} != 1 ]] || exit 1
case "$*" in
    *"--ur10e-task yellow_block"*) echo "pi05_ur10e_yellow_v3_sim v2" ;;
    *"--ur10e-task vegetable"*) echo "${VEGETABLE_RESULT:-pi05_ur10e_vegetable_all157_action_expert_rtc v2}" ;;
    *) exit 2 ;;
esac
""",
    )

    def run(task, *args, **extra):
        trace.write_text("")
        env = {
            "PATH": str(tools),
            "TRACE": str(trace),
            "ROBOT_IP": "offline",
            "PI05_CHECKPOINT": str(checkpoint),
            "EXISTS": "0",
            "BUSY": "0",
            **extra,
        }
        script = repo / "examples" / f"ur10e_{task}" / "start_tmux.sh"
        result = subprocess.run(
            ["/bin/bash", script, *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=10, check=False
        )
        return result.returncode, trace.read_text(), result.stdout, result.stderr

    return run


@pytest.mark.parametrize(
    ("task", "window", "session_var", "config"),
    [
        ("basket", "stage1", "PI05_TMUX_SESSION", "pi05_ur10e_vegetable_all157_action_expert_rtc"),
        ("slot", "slot", "PI05_SLOT_TMUX_SESSION", "pi05_ur10e_yellow_v3_sim"),
    ],
)
def test_create_and_restore(launcher, task, window, session_var, config):
    code, trace, _, _ = launcher(task, "--detach", "--max-steps", "80", "--prompt", "test prompt")
    assert code == 0
    assert f"-n {window}" in trace
    assert f"@{window}_title" in trace
    assert f"PI05_POLICY_CONFIG={config}" in trace
    assert f"{session_var}=" in trace
    assert "PI05_MAX_STEPS=80 PI05_PROMPT=test prompt" in trace
    assert trace.count("respawn-pane") == 4
    code, trace, _, _ = launcher(task, "--detach", EXISTS="1")
    assert code == 0
    assert "--shell model" in trace
    assert "--pane " not in trace


@pytest.mark.parametrize("task", ["basket", "slot"])
def test_busy_and_invalid_options(launcher, task):
    code, trace, _, _ = launcher(task, "--detach", BUSY="1")
    assert code == 1
    assert "new-session" not in trace
    for invalid in (["--max-steps", "-1"], ["--prompt", " "], ["--rtc-version", "v9"]):
        code, trace, _, _ = launcher(task, *invalid)
        assert code == 2
        assert not trace


@pytest.mark.parametrize("task", ["basket", "slot"])
def test_shutdown_order(launcher, task):
    code, trace, _, _ = launcher(task, "--quit", EXISTS="1")
    assert code == 0
    assert trace.index("send-keys -t %3 C-c") < trace.index("python3 - offline") < trace.index("kill-session")


@pytest.mark.parametrize("task", ["basket", "slot"])
def test_switch_checkpoint(launcher, tmp_path, task):
    code, trace, _, _ = launcher(
        task,
        "--switch-checkpoint",
        str(tmp_path / "test checkpoint"),
        TMUX_PANE="%9",
        PI05_RTC_VERSION="v1",
        PI05_POLICY_CONFIG="original",
        VEGETABLE_RESULT="pi05_ur10e_vegetable_stage1_action_expert v1",
    )
    assert code == 0
    assert trace.index("--pane model") < trace.index("--pane rollout")
    assert "respawn-pane -k -t %9" in trace
    assert "original" not in trace
    assert trace.index("--check-only") < trace.index("respawn-pane")
    if task == "slot":
        assert "PI05_POLICY_CONFIG=pi05_ur10e_yellow_v3_sim" in trace
        assert "PI05_RTC_VERSION=v2" in trace
        assert "ROBOT_IP=offline" in trace
    else:
        assert "PI05_POLICY_CONFIG=pi05_ur10e_vegetable_stage1_action_expert" in trace
        assert "PI05_RTC_VERSION=v1" in trace


@pytest.mark.parametrize("task", ["basket", "slot"])
def test_failed_check_keeps_running_panes(launcher, tmp_path, task):
    for args in (["--detach"], ["--switch-checkpoint", str(tmp_path / "test checkpoint")]):
        code, trace, _, _ = launcher(task, *args, BAD_CHECKPOINT="1")
        assert code == 1
        assert "--check-only" in trace
        assert "tmux " not in trace


def test_v2_denoising_override_checked_before_reload(launcher, tmp_path):
    args = ("slot", "--switch-checkpoint", str(tmp_path / "test checkpoint"))
    code, trace, _, _ = launcher(*args, PI05_RTC_DENOISE_STEPS="0")
    assert code == 1
    assert "tmux " not in trace
    code, trace, _, _ = launcher(*args, PI05_RTC_DENOISE_STEPS="8")
    assert code == 0
    assert "PI05_RTC_DENOISE_STEPS=8" in trace
