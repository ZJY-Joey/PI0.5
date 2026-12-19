"""Exercise the actual RTDE homing routine with disconnected, simulated interfaces."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from teleop_ur10e_rtde.driver import RobotiqGripperConfig
from ur_capture.driver import GelloDriver

# ruff: noqa: SLF001 - inject mock devices without opening a robot connection.


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.setenv("PI05_SLOT_HOMING", "1")
    robot = GelloDriver("unused", gripper=RobotiqGripperConfig(enabled=True), max_downward_delta_m=0.32)
    robot._rtde_receive = MagicMock()
    robot._rtde_receive.getActualTCPPose.return_value = [-0.64, 0.0, 0.53, 0.0, 3.14, 0.0]
    robot._rtde_control = MagicMock()
    robot._rtde_control.isJointsWithinSafetyLimits.return_value = True
    robot._gripper = MagicMock()
    robot._gripper.actual_position.return_value = 3
    return robot


def home(driver, before, *, limit=1.0, after=None):
    receiver = driver._rtde_receive
    receiver.getActualQ.side_effect = [before, np.zeros(6) if after is None else after]
    try:
        return driver.initialize_capture_pose(
            np.zeros(6),
            speed=0.1,
            acceleration=0.2,
            max_joint_delta=limit,
            joint_tolerance=0.015,
            gripper_open_max_pos=15,
        )
    finally:
        assert driver._rtde_receive is receiver


@pytest.mark.parametrize("j6", [-1.1, -1.0557, 1.0557, 1.1])
def test_slot_allows_only_the_extra_wrist_travel(driver, j6):
    result = home(driver, [1.0] * 5 + [j6])
    assert result["max_joint_delta_before_rad"] == abs(j6)
    driver._rtde_control.servoStop.assert_called_once_with()
    driver._rtde_control.isJointsWithinSafetyLimits.assert_called_once_with([0.0] * 6)
    driver._rtde_control.moveJ.assert_called_once()
    assert driver._rtde_control.moveJ.call_args.args == ([0.0] * 6, 0.1, 0.2, False)
    assert driver._rtde_receive.getActualQ.call_count == 2


@pytest.mark.parametrize("axis", range(5))
def test_larger_j6_error_cannot_mask_other_axes(driver, axis):
    before = [0.0] * 5 + [1.0557]
    before[axis] = -1.0001
    with pytest.raises(RuntimeError, match=f"J{axis + 1} delta"):
        home(driver, before)
    driver._rtde_control.moveJ.assert_not_called()
    driver._gripper.move.assert_not_called()


@pytest.mark.parametrize("j6", [1.1001, -1.1001, 2 * np.pi, np.nan])
def test_rejects_invalid_or_excessive_wrist_travel(driver, j6):
    with pytest.raises(RuntimeError, match="J6 delta|invalid actual"):
        home(driver, [0.0] * 5 + [j6])
    driver._rtde_control.moveJ.assert_not_called()
    driver._gripper.move.assert_not_called()


def test_capture_and_custom_limits_are_unchanged(driver, monkeypatch):
    with pytest.raises(RuntimeError, match="exceeds 0.8000"):
        home(driver, [0.0] * 5 + [0.9], limit=0.8)
    monkeypatch.delenv("PI05_SLOT_HOMING")
    with pytest.raises(RuntimeError, match="exceeds 1.0000"):
        home(driver, [0.0] * 5 + [1.0557])
    driver._rtde_control.moveJ.assert_not_called()
    driver._gripper.move.assert_not_called()


def test_controller_can_still_reject_homing(driver):
    driver._rtde_control.isJointsWithinSafetyLimits.return_value = False
    with pytest.raises(RuntimeError, match="safety check rejected"):
        home(driver, [0.0] * 5 + [1.0557])
    driver._rtde_control.moveJ.assert_not_called()
    driver._gripper.move.assert_not_called()


def test_final_tolerance_is_unchanged(driver):
    with pytest.raises(RuntimeError, match="final joint error"):
        home(driver, [0.0] * 5 + [1.0557], after=[0.0] * 5 + [0.016])
