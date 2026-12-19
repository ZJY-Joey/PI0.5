"""Check RECAP handoff and binary trigger commands with simulated feedback."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import call

import numpy as np
import pytest
from ur_capture import recap_control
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


def test_partial_handoff_never_snaps_on_confirmation_or_small_jitter(handoff):
    send, sample = handoff(128)
    for ticks in (1977, 1976, 1978, 2100):
        sample(ticks)
    send.assert_not_called()
    sample(1940)
    send.assert_called_once_with(1.0, gello=True)


def test_partial_handoff_can_open_directly(handoff):
    send, sample = handoff(128)
    sample(1977)
    sample(2240)
    send.assert_called_once_with(0.0, gello=True)


def test_trigger_match_checks_travel_even_below_ten_percent(handoff):
    send, sample = handoff(0)
    with pytest.raises(RuntimeError, match="matched trigger"):
        sample(2240)
    send.assert_not_called()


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
