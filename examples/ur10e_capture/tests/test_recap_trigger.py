"""Check RECAP handoff and binary trigger commands with simulated feedback."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import call

import numpy as np
import pytest
from ur_capture import recap_control
from ur_capture import recap_manual
from ur_capture.recap_control import RecapControl


@pytest.fixture
def handoff(monkeypatch):
    clock = SimpleNamespace(ns=1_000_000_000)
    clock.monotonic = lambda: clock.ns * 1e-9
    clock.monotonic_ns = lambda: clock.ns
    monkeypatch.setattr(recap_control, "time", clock)

    def start(preset):
        receiver = MagicMock()
        driver = MagicMock(_rtde_receive=receiver)
        driver.read_gripper_actual_position.return_value = {"open_positive": 1 - preset / 255}
        driver.read_applied_action.return_value = {
            "target_tcp_pose_rotvec": [0.0] * 6,
            "gripper_action_open_positive": 1 - preset / 255,
            "gripper_status": {"PRE": preset},
        }
        emit = MagicMock()
        control = RecapControl(driver, emit, np.ones(6), np.ones(6), 0.25, 0.1)
        control.count = 1
        control.hold(None)
        assert emit.call_args.kwargs["trigger_threshold"] == 0.10

        def sample(ticks, elapsed_ms=120):
            clock.ns += elapsed_ms * 1_000_000
            seq = control.hand_seq + 1
            message = {
                "hand_seq": seq,
                "sample_ns": clock.ns,
                "ticks": [100] * 6 + [ticks],
                "confirmed": seq == 0,
            }
            control.human(message, seq, np.zeros(6))
            clock.ns += 10_000_000
            receiver.getTimestamp.return_value = seq + 1
            assert control.confirm()
            driver.send_gello_delta.assert_not_called()

        return driver.send_gripper, sample

    return start


def test_close_at_ten_percent_and_release_below_it(handoff):
    send, sample = handoff(0)
    for ticks in (2305, 2280, 2240):
        sample(ticks)
    send.assert_not_called()
    for ticks in (2239, 1979, 1652, 2239):
        sample(ticks)
    send.assert_called_once_with(1.0, gello=True)
    sample(2240)
    sample(2305)
    assert send.call_args_list == [call(1.0, gello=True), call(0.0, gello=True)]


@pytest.mark.parametrize(
    ("preset", "ticks", "deeper", "other", "target"),
    [
        (245, 1887, 1652, 2240, 0.0),  # Closed command at 96%, trigger at 64%.
        (26, 2239, 1652, 2240, 0.0),
        (25, 2240, 2305, 2239, 1.0),
        (0, 2240, 2305, 2239, 1.0),
    ],
)
def test_handoff_holds_until_trigger_switches_state(handoff, preset, ticks, deeper, other, target):
    send, sample = handoff(preset)
    sample(ticks)
    sample(deeper)
    sample(ticks)
    send.assert_not_called()
    sample(other)
    sample(other)
    send.assert_called_once_with(target, gello=True)


@pytest.mark.parametrize(("preset", "ticks"), [(245, 2305), (26, 2240), (25, 2239), (0, 1652)])
def test_mismatched_states_cannot_arm(handoff, preset, ticks):
    send, sample = handoff(preset)
    with pytest.raises(RuntimeError, match="matched trigger"):
        sample(ticks)
    send.assert_not_called()


@pytest.mark.parametrize(
    ("preset", "ticks", "instruction", "match"),
    [(245, 1887, "扣住扳机", True), (5, 2240, "松开扳机", True), (245, 2305, "扣住扳机", False)],
)
def test_operator_only_matches_open_or_closed(monkeypatch, capsys, preset, ticks, instruction, match):
    backend = MagicMock()
    backend.poll.side_effect = [{"kind": "held", "grip": preset}, None, {"kind": "manual_limit"}]
    keys = SimpleNamespace(confirm=False)

    def stopping():
        keys.confirm = True
        return False

    monkeypatch.setattr(recap_manual, "leader_port", MagicMock())
    monkeypatch.setattr(recap_manual, "read_all_positions", lambda _fd: [100] * 6 + [ticks])
    recap_manual.takeover(backend, keys, stopping, "test", lambda: None)
    text = capsys.readouterr().out
    assert instruction in text
    assert "%" not in text
    assert [item.args[0] for item in backend.send_control.call_args_list] == (["hold", "manual"] if match else ["hold"])


def test_rapid_changes_respect_existing_command_interval(handoff):
    send, sample = handoff(255)
    sample(1652)
    sample(2305, 20)
    send.assert_not_called()
    sample(2305, 70)
    send.assert_called_once_with(0.0, gello=True)
    sample(2239, 20)
    sample(2305, 80)
    send.assert_called_once_with(0.0, gello=True)
