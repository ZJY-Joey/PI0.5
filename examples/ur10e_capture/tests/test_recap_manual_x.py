"""Exercise GELLO handoff boundaries with simulated RTDE feedback only."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from ur_capture.driver import GelloDriver

# ruff: noqa: SLF001 - inject RTDE doubles without connecting to hardware.


@pytest.fixture
def robot():
    driver = GelloDriver("unused", max_downward_delta_m=0.32)
    driver._rtde_control = MagicMock()
    driver._rtde_receive = MagicMock()
    driver._rtde_receive.getActualQ.return_value = [0.0] * 6
    driver._rtde_control.isPoseWithinSafetyLimits.return_value = True
    driver._rtde_control.isJointsWithinSafetyLimits.return_value = True
    driver.enable()
    driver._current_target_pose = np.array([-0.51, 0.42, 0.53, 0.0, 0.0, 0.0])
    driver.reset_downward_reference()
    driver._gello_kinematics = MagicMock()
    driver._gello_kinematics.pose.return_value = np.array([-0.4992, 0.43, 0.27, 0.0, 0.0, 0.0])
    return driver


def test_confirmed_recap_manual_x_never_changes_policy_or_collection(robot):
    control = robot._rtde_control
    pose = robot._gello_kinematics.pose.return_value.tolist()
    robot.send_gello_delta([0.001] * 6, 1 / 30, recap_controller_x=True)
    control.isPoseWithinSafetyLimits.assert_called_once_with(pose)
    control.isJointsWithinSafetyLimits.assert_called_once()
    control.servoJ.assert_called_once()
    assert robot.max_tcp_x_m == -0.5
    assert not robot._is_target_within_safety_limits(pose)
    with pytest.raises(RuntimeError, match="exceeds maximum"):
        robot.send_gello_delta([0.001] * 6, 1 / 30)
    control.servoJ.assert_called_once()


@pytest.mark.parametrize("condition", ["workspace", "floor", "joint", "pose", "missing", "speed", "checks"])
def test_recap_preserves_other_guards(robot, condition):
    control = robot._rtde_control
    workspace = None
    if condition == "workspace":
        workspace = np.array([[-1, -0.5], [-1, 1], [0, 1]])
    elif condition == "floor":
        robot._gello_kinematics.pose.return_value[2] = 0.1
    elif condition == "joint":
        control.isJointsWithinSafetyLimits.return_value = False
    elif condition == "pose":
        control.isPoseWithinSafetyLimits.return_value = False
    elif condition == "missing":
        control.isPoseWithinSafetyLimits = None
    elif condition == "speed":
        robot.gello_speed_limit_enabled = False
    elif condition == "checks":
        robot.check_safety_limits = False
    with pytest.raises(RuntimeError):
        robot.send_gello_delta([0.001] * 6, 1 / 30, workspace=workspace, recap_controller_x=True)
    control.servoJ.assert_not_called()
    assert robot.max_tcp_x_m == -0.5


def test_recap_preserves_site_x_boundary(robot):
    robot.max_tcp_x_m = -0.55
    with pytest.raises(RuntimeError, match="configured TCP X boundary"):
        robot.send_gello_delta([0.001] * 6, 1 / 30, recap_controller_x=True)
    robot._rtde_control.servoJ.assert_not_called()
    assert robot.max_tcp_x_m == -0.55
