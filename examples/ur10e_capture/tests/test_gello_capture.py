import unittest
from unittest.mock import MagicMock

import numpy as np

from ur_capture.driver import GelloDriver
from ur_capture.gello_capture import GelloMapping
from ur_capture.gello_kinematics import GelloKinematics


class GelloCaptureTests(unittest.TestCase):
    def test_release_rebase_wrap_and_direction(self):
        origin = np.arange(6, dtype=float)
        mapping = GelloMapping(origin, [1, 1, -1, 1, 1, 1])
        self.assertIsNone(mapping.update([4090] * 6 + [1652]))
        goal, grip = mapping.update([4090] * 6 + [2305])
        np.testing.assert_array_equal(goal, origin)
        self.assertEqual(grip, 0)
        goal, grip = mapping.update([0] * 6 + [1652])
        np.testing.assert_allclose(goal - origin, np.array([1, 1, -1, 1, 1, 1]) * 6 * 2 * np.pi / 4096)
        self.assertEqual(grip, 1)
        with self.assertRaises(ValueError):
            mapping.update([1024] * 6 + [2305])

    def test_calibrated_chain_with_rotated_tool_offset(self):
        dh = np.zeros((4, 6))
        dh[1, 0] = 0.4
        dh[2, 0] = 0.2
        model = GelloKinematics(dh, np.array([0.1, 0.0, 0.05, 0.0, 0.0, np.pi / 2]))
        q = [np.pi / 2, 0, 0, 0, 0, 0]
        expected = np.array([0, 0.5, 0.25, 0, 0, np.pi])
        model.verify(q, expected)
        np.testing.assert_allclose(model.pose(q)[:3], expected[:3], atol=1e-12)
        for offset in ([0.202, 0, 0, 0, 0, 0], [0, 0, 0, 0.5, 0, 0]):
            with self.assertRaises(RuntimeError):
                model.verify(q, expected + offset)

    def test_joint_step_and_workspace_guards(self):
        driver = GelloDriver("unused", max_downward_delta_m=0.32)
        control = driver._rtde_control = MagicMock()
        receiver = driver._rtde_receive = MagicMock()
        driver.enable()
        receiver.getActualQ.return_value = [0.0] * 6
        pose = [-0.6, 0.0, 0.5, 0.0, 0.0, 0.0]
        driver._current_target_pose = np.array(pose)
        driver.reset_downward_reference()
        model = driver._gello_kinematics = MagicMock()
        model.pose.return_value = np.asarray(pose)
        driver.send_gello_joints([0.1] * 6, 0.05)
        angles = control.servoJ.call_args.args[0]
        np.testing.assert_allclose(angles, [np.deg2rad(0.1)] * 6)
        control.servoJ.reset_mock()
        for unsafe in ([-0.45, 0.0, 0.5, 0.0, 0.0, 0.0], [-0.6, 0.0, 0.1, 0.0, 0.0, 0.0]):
            model.pose.return_value = np.asarray(unsafe)
            with self.assertRaises(RuntimeError):
                driver.send_gello_joints([0.1] * 6, 0.05)
        model.pose.return_value = np.asarray(pose)
        control.isJointsWithinSafetyLimits.return_value = False
        with self.assertRaises(RuntimeError):
            driver.send_gello_joints([0.1] * 6, 0.05)
        control.servoJ.assert_not_called()
