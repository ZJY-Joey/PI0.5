"""Offline operator workflow. Uses a simulated controller and real dual-video encode/import."""

# ruff: noqa: SLF001, PT027  # ROS mocks and unittest-only deployment image.
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import torch
from ur_capture import recap_manual
from ur_capture.recap_control import RecapControl
from ur_capture.recap_record import CAPTURE_MOUNT
from ur_capture.recap_record import PairFeed
from ur_capture.recap_record import Trial
from ur_capture.recap_record import validate_server

from examples.ur10e_basket import manual_chunk_ur10e as rollout
from examples.ur10e_basket.manual_chunk_ur10e import run_openpi_stage1
from openpi.training.recap import PROMPT
from openpi.training.recap import prepare
from openpi.training.recap import value
from scripts import serve_policy


class Camera:
    def __init__(self):
        self.i = 0

    def latest_pair(self):
        now = time.monotonic_ns()
        pair = SimpleNamespace(pair_sequence=self.i)
        for j, key in enumerate(("opst_frame", "wrist_frame")):
            image = np.full((96, 128, 3), 35 + j * 50 + self.i % 128, np.uint8)
            setattr(pair, key, SimpleNamespace(bgr=image, capture_monotonic_ns=now - 100))
        return pair

    def wait_next_pair(self, last, timeout_sec):
        time.sleep(0.023)
        self.i += 1
        return self.latest_pair()


def build_parent(path, short):
    cfg = "pi05_ur10e_yellow_" + short
    asset = "yellow_v5" if short.startswith("v5") else "yellow_v4_mix" if short.endswith("mix") else "yellow_v4_sim"
    norm = path / "assets" / asset / "train"
    norm.mkdir(parents=True)
    stats = {"q01": [-1] * 7, "q99": [1] * 7}
    (norm / "norm_stats.json").write_text(json.dumps({"norm_stats": {"state": stats, "actions": stats}}))
    (path / "model.safetensors").write_bytes(b"fixture")
    torch.save({"config": {"name": cfg}}, path / "metadata.pt")
    if short.startswith("v5"):
        (path / "sources.json").write_text(json.dumps({"config": cfg}))
    return cfg


def episode(root, server, split, manual):
    trial = Trial(root, "case_" + split, split, server, PROMPT, np.zeros(6), np.array, 20, 900, operator="test")
    feed = PairFeed(Camera(), trial)
    feed.start()
    try:
        for i in range(110 if manual else 55):
            if i == 55:
                trial.ack({"kind": "held", "dropped": 1})
                time.sleep(0.18)
                trial.ack({"kind": "manual_ready"})
            human = i >= 55
            if not human and i % 20 == 0:
                t = time.monotonic_ns()
                trial.pair_id = feed.latest_pair().pair_sequence
                trial.prediction({"state": np.zeros(7)}, t / 1e9, t, np.ones((50, 7)), t + 1)
                trial.submitted(i // 20 + 1)
                trial.ack({"kind": "started", "seq": i // 20 + 1, "offset": 0})
            t = time.monotonic_ns()
            trial.ack(
                {
                    "kind": "trace",
                    "command_id": i,
                    "observation_ns": t - 100,
                    "timestamp_ns": t,
                    "feedback_ns": t + 1000,
                    "source": "human" if human else "model",
                    "applied": [0.21] * 7,
                    "state": [0.07] * 7,
                    "chunk_id": None if human else i // 20 + 1,
                    "action_index": i % 20,
                    "session": "test",
                }
            )
            time.sleep(1 / 30)
        trial.ack({"kind": "closed", "count": len(trial.traces), "dropped": 0})
    finally:
        feed.close()
    trial.save("manual" if manual else "stopped")
    trial = Trial.pending(trial.folder)
    trial.review(success=True, approve=manual)
    return trial


def controller():
    driver = MagicMock()
    driver.read_gripper_actual_position.return_value = {"open_positive": 1.0}
    driver.read_applied_action.return_value = {
        "target_tcp_pose_rotvec": [0.08] * 6,
        "gripper_action_open_positive": 1.0,
        "gripper_status": {"PRE": 0},
    }
    driver._rtde_receive.getTimestamp.return_value = 2
    emit = MagicMock()
    control = RecapControl(driver, emit, np.ones(6), np.ones(6), 0.25, 0.1)
    obs = control.observe(np.zeros(6))
    control.dispatched(obs, time.monotonic() - 0.012, 1, 0, 1)
    assert control.confirm()
    assert emit.call_args.kwargs["applied"] == [0.08] * 6 + [1.0]
    return driver, control


class Capture(unittest.TestCase):
    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "weights with spaces"
            env = {**os.environ, "PI05_V4_ROOT": str(root), "PI05_V5_ROOT": str(root)}
            for short, name in (
                ("v4_sim", "sim/6000"),
                ("v4_mix", "mix/4000"),
                ("v4_ft", "ft-sim4k/1500"),
                ("v4_ft_mix", "ft-mix6k/1500"),
                ("v5_joint", "v5/experiment/1000"),
                ("v5_recap", "v5/recap/500"),
                ("v5_sim", "v5/sim/500"),
                ("v5_base", "v5/base/1000"),
            ):
                path = root / name.removeprefix("v5/")
                cfg = build_parent(path, short)
                command = [
                    "bash",
                    "examples/ur10e_slot/start_tmux.sh",
                    "--name",
                    name,
                    "--check",
                    "--recap",
                    str(root / "logs"),
                ]
                text = subprocess.check_output(command, env=env, text=True)
                assert f"config={cfg}\n" in text
                assert f"checkpoint={path}\n" in text
                assert not (root / "logs").exists()
            result = subprocess.run(
                [*command, "--config", "pi05_ur10e_yellow_v4_sim"], env=env, check=False, capture_output=True
            )
            assert result.returncode
            (path / "sources.json").unlink()
            assert subprocess.run(command, env=env, check=False, capture_output=True).returncode

    def test_recording_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_parent(root / "mix/4000", "v4_mix")
            env = {**os.environ, "PI05_V4_ROOT": str(root)}
            env.pop("PI05_RECAP_DIR", None)
            cmd = ["bash", "examples/ur10e_slot/start_tmux.sh", "--name", "mix/4000", "--check"]

            def check(*args):
                result = subprocess.check_output([*cmd, *args], env=env, text=True)
                return dict(line.split("=", 1) for line in result.splitlines())

            capture = Path("examples/ur10e_capture/capture-tmux.sh").read_text()
            data_root = CAPTURE_MOUNT / "pi_recording"
            assert f"--data-root {data_root}'" in capture
            assert check()["recap"] == "off"
            assert check("--recap")["recap"] == str(data_root / "training_raw/recap")
            assert check("--recap", "--split", "val")["split"] == "val"
            assert check("--recap")["weight_name"] == "v4/mix/4000"
            tags = check("--recap", "--session", "复测 A", "--weight-name", "基线 4k")
            assert tags["session"] == "复测 A"
            assert tags["weight_name"] == "基线 4k"
            assert tags["checkpoint"] == str(root / "mix/4000")
            for bad in [("--session", "A"), ("--recap", "--session", "  "), ("--recap", "--weight-name", "a\nb")]:
                assert subprocess.run([*cmd, *bad], env=env, check=False, capture_output=True).returncode
            env["PI05_RECAP_DIR"] = str(root / "env records")
            assert check("--recap")["recap"] == env["PI05_RECAP_DIR"]
            assert check("--recap", str(root / "custom records"))["recap"] == str(root / "custom records")
            assert not (root / "custom records").exists()
            assert not (root / "env records").exists()

    def test_unmounted_between_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            mount = Path(tmp).resolve() / "disconnected"
            root = mount / "pi_recording/training_raw/recap"
            with patch("ur_capture.recap_record.CAPTURE_MOUNT", mount), self.assertRaisesRegex(RuntimeError, "未挂载"):
                Trial(root, "case", "train", {"model_sha256": "a" * 64}, PROMPT, np.zeros(6), np.array, 20, 900)
            assert not mount.exists()

    def test_recap_session_lifecycle(self):
        # Store the pane arguments instead of starting a camera, controller or policy process.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("mix", "sim"):
                build_parent(root / group / "4000", "v4_" + group)
            stub = root / "tmux"
            stub.write_text(
                """#!/usr/bin/env bash
set -eu
case "$1" in
    has-session) test -e "$STUB/live" ;;
    new-session) touch "$STUB/live"; echo '%1' ;;
    split-window) echo '%2' ;;
    set-option) if [[ "$4" == @slot_recap_* ]]; then printf %s "$5" > "$STUB/$4"; fi ;;
    show-option) cat "$STUB/$5" ;;
    display-message) echo 'capture:0' ;;
    list-panes) echo '%2|OpenPI RTC V2' ;;
    respawn-pane) printf '%s\\n' "$@" > "$STUB/pane" ;;
    select-pane) ;;
    *) exit 2 ;;
esac
"""
            )
            stub.chmod(0o755)
            (root / "ss").symlink_to("/bin/true")
            env = {k: v for k, v in os.environ.items() if not k.startswith(("PI05_", "TMUX"))}
            env.update(STUB=tmp, PATH=f"{tmp}:{env['PATH']}", PI05_V4_ROOT=tmp)
            cmd = ["bash", "examples/ur10e_slot/start_tmux.sh"]
            start = [*cmd, "--name", "mix/4000", "--recap", str(root / "logs"), "--detach"]

            def pane():
                return dict(s.split("=", 1) for s in (root / "pane").read_text().splitlines() if s.startswith("PI05_"))

            subprocess.run([*start, "--session", "组 A", "--weight-name", "测试基线"], env=env, check=True)
            first = pane()
            uid = first["PI05_RECAP_SESSION_ID"]
            assert uid
            assert first["PI05_RECAP_WEIGHT_NAME"] == "测试基线"
            subprocess.run(start, env=env, check=True)
            assert (root / "@slot_recap_session_id").read_text() == uid
            assert subprocess.run([*start, "--session", "组 B"], env=env, check=False).returncode
            subprocess.run(
                [*cmd, "--switch-checkpoint", str(root / "sim/4000")],
                env={**env, **first, "TMUX_PANE": "%3"},
                check=True,
            )
            switched = pane()
            assert switched["PI05_RECAP_SESSION_ID"] == uid
            assert switched["PI05_RECAP_SESSION"] == "组 A"
            assert switched["PI05_RECAP_WEIGHT_NAME"] == ""
            assert switched["PI05_CHECKPOINT"] == str(root / "sim/4000")
            (root / "live").unlink()
            subprocess.run([*start, "--session", "组 A"], env=env, check=True)
            assert pane()["PI05_RECAP_SESSION_ID"] != uid

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "checkpoint"
            cfg = build_parent(path, "v5_joint")
            args = serve_policy.Args(
                policy=serve_policy.Checkpoint(config=cfg, dir=str(path)), rtc=True, rtc_version="v2"
            )
            with patch.dict(
                os.environ,
                {
                    "PI05_CHECKPOINT": str(path),
                    "PI05_POLICY_CONFIG": cfg,
                    "PI05_RTC_VERSION": "v2",
                    "PI05_RECAP_DIR": str(root),
                },
            ):
                meta = serve_policy.build_policy_metadata(args, SimpleNamespace(metadata={}))
                validate_server(meta)
                with self.assertRaises(RuntimeError):
                    validate_server({**meta, "checkpoint_dir": "old-server"})
            train = episode(root, meta, "train", manual=True)
            val = episode(root, meta, "val", manual=False)
            assert train.outcome["assisted_success"]
            assert not train.outcome["autonomous_success"]
            assert val.outcome["autonomous_success"]
            assert train.outcome["interventions"] == 1
            prepare.prepare(root / "reviewed", root / "cache")
            with np.load(root / "cache/cache" / (train.id + ".npz")) as z:
                np.testing.assert_allclose(z["actions"], 0.21)
                np.testing.assert_allclose(z["state"], 0.07)
                assert z["human"].sum() == 55
                rows = json.loads((root / "cache/manifest.json").read_text())
                row = next(r for r in rows if r["name"] == train.id)
                assert row["test_session_id"] == train.meta["test_session_id"]
                assert row["weight_name"] == train.meta["weight_name"]
                assert row["model_sha256"] == meta["model_sha256"]
                windows = value.advantages(row, z["human"], np.zeros(110), 900)
                assert len(windows) == 12
                assert sum(a is None for i, a in windows) == 6
                assert [i for i, a in windows] == [*range(6), *range(55, 61)]
            print("paired RGB, controller targets, 55 autonomous + 55 human steps, 6+6 eligible starts")

    def test_rebase_and_feedback(self):
        driver, control = controller()
        control.hold(None)
        assert driver.stop_servo.called
        control.held_since -= 1
        msg = {
            "hand_seq": 0,
            "ticks": [100] * 6 + [2305],
            "sample_ns": time.monotonic_ns() - 50_000_000,
            "confirmed": True,
        }
        control.human(msg, 1, np.zeros(6))
        driver.rebase_gello.assert_called_once()
        driver.send_gello_delta.assert_not_called()
        driver.send_gripper.assert_not_called()
        time.sleep(0.01)
        control.confirm()
        with self.assertRaises(RuntimeError):
            control.human(msg, 2, np.zeros(6))
        control.human(
            {**msg, "hand_seq": 1, "sample_ns": time.monotonic_ns(), "ticks": [103] * 6 + [2305]}, 2, np.zeros(6)
        )
        driver.send_gello_delta.assert_called_once()
        assert control.mode == "human"

    def test_manual_x_needs_backend_offer_and_first_confirmed_sample(self):
        for offer, confirm in ((False, True), (True, False), (True, True)):
            driver, control = controller()
            control.offer_controller_x = offer
            control.hold(None)
            assert control.emit.call_args.kwargs["offer_controller_x"] == offer
            control.held_since -= 1
            first = {
                "hand_seq": 0, "ticks": [100] * 6 + [2305], "sample_ns": time.monotonic_ns() - 50_000_000,
                "confirmed": True, "confirm_controller_x": confirm,
            }
            control.human(first, 1, np.zeros(6))
            driver.send_gello_delta.assert_not_called()
            time.sleep(0.01)
            assert control.confirm()
            control.human(
                {"hand_seq": 1, "ticks": [103] * 6 + [2305], "sample_ns": time.monotonic_ns(),
                 "confirm_controller_x": not confirm}, 2, np.zeros(6),
            )
            assert driver.send_gello_delta.call_args.kwargs["recap_controller_x"] is (offer and confirm)

    def test_reject_trigger_and_stale(self):
        for sample, trigger, confirmed in ((0.001, 1652, True), (0.5, 2305, True), (0.001, 2305, False)):
            driver, control = controller()
            control.hold(None)
            control.held_since -= 1
            msg = {
                "hand_seq": 0,
                "ticks": [1] * 6 + [trigger],
                "sample_ns": time.monotonic_ns() - int(sample * 1e9),
                "confirmed": confirmed,
            }
            with self.assertRaises(RuntimeError):
                control.human(msg, 1, np.zeros(6))
            driver.send_gello_delta.assert_not_called()
            driver.send_gripper.assert_not_called()

    def test_no_policy_after_takeover(self):
        backend = MagicMock()
        backend.supports_adaptive_handoff = True
        actions = np.zeros((50, 7))
        backend.poll.return_value = {
            "kind": "prefetch",
            "state": [0] * 7,
            "capture": time.monotonic(),
            "inference_delay": 5,
            "previous_actions": actions[:5],
        }

        def observe(_started, snapshot=None):
            return {}, time.monotonic()

        def predict(obs):
            if obs.get("prefix_delay"):
                time.sleep(0.03)
            return actions

        result = run_openpi_stage1(
            predict,
            observe,
            lambda: None,
            backend,
            20,
            None,
            rtc_prefix=np.array,
            rtc_mode="v2",
            max_steps=900,
            takeover=iter([False, True]).__next__,
        )
        assert result == "manual"
        backend.submit.assert_called_once()
        backend.stop.assert_called_once()

    def test_takeover_key_marks_first_problem(self):
        for key in (b"h", b"H", b"f", b"F", b" "):
            keys = rollout._TerminalSpaceStopper()
            read_fd, write_fd = os.pipe()
            with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
                keys._fd = reader.fileno()
                writer.write(key)
                assert keys.space_pressed() == (key == b" ")
                assert keys.flag == (key != b" ")
                assert keys.takeover == (key.lower() == b"h")
                assert not keys.confirm

    def test_handoff_keeps_earlier_problem_frame(self):
        trial = MagicMock(first_failure=None)
        feed = MagicMock()
        feed.latest_pair.side_effect = [SimpleNamespace(pair_sequence=42), SimpleNamespace(pair_sequence=65)]
        with patch("builtins.print") as notify:
            rollout._mark_first_failure(trial, feed)
            rollout._mark_first_failure(trial, feed)
        assert trial.first_failure == 42
        trial.event.assert_called_once_with("failure_mark", evidence_frame=42)
        notify.assert_called_once()

    def test_handshake(self):
        backend = MagicMock()
        backend.poll.side_effect = [{"kind": "held", "grip": 0}, None, {"kind": "manual_limit"}]
        keys = SimpleNamespace(confirm=False)

        def stopping():
            keys.confirm = True
            return False

        with (
            patch.object(recap_manual, "leader_port"),
            patch.object(recap_manual, "read_all_positions", return_value=[100] * 6 + [2305]),
        ):
            recap_manual.takeover(backend, keys, stopping, "test", lambda: None)
        assert [c.args[0] for c in backend.send_control.call_args_list] == ["hold", "manual"]


if __name__ == "__main__":
    unittest.main()
