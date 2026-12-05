import unittest
from unittest.mock import MagicMock

import numpy as np

from ur_capture.driver import GelloDriver
from ur_capture.gello_capture import RADIANS_PER_TICK, GelloDeltas
from ur_capture.gello_kinematics import GelloKinematics


class GelloCaptureTests(unittest.TestCase):
    def test_first_sample_and_encoder_jitter_produce_no_increment(self):
        deltas = GelloDeltas()
        for sample in (4095, 0, 4094, 4095):
            np.testing.assert_array_equal(deltas.update([sample] * 6), [0] * 6)

        np.testing.assert_array_equal(deltas.update([2] * 6), [3] * 6)
        np.testing.assert_array_equal(deltas.update([2] * 6), [0] * 6)
        np.testing.assert_array_equal(deltas.update([0] * 6), [-2] * 6)
        with self.assertRaises(ValueError):
            deltas.update([1024] * 6)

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
        receiver.getActualQ.return_value = [0.3] * 6
        pose = [-0.6, 0.0, 0.5, 0.0, 0.0, 0.0]
        driver._current_target_pose = np.array(pose)
        driver.reset_downward_reference()
        model = driver._gello_kinematics = MagicMock()
        model.pose.return_value = np.asarray(pose)
        driver.send_gello_delta([0.1] * 6, 0.05)
        angles = control.servoJ.call_args.args[0]
        np.testing.assert_allclose(angles, [0.3 + np.deg2rad(0.1)] * 6)
        driver.send_gello_delta([-0.001] * 6, 0.05)
        np.testing.assert_allclose(control.servoJ.call_args.args[0], [0.3 + np.deg2rad(0.1) - 0.001] * 6)
        driver.gello_commanded_joints = None
        driver.gello_joint_speed_rad_s = np.deg2rad([6, 2, 2, 2, 2, 2])
        driver.send_gello_delta([0.1, 0, 0, 0, 0, 0], 0.1)
        np.testing.assert_allclose(control.servoJ.call_args.args[0], [0.3 + np.deg2rad(0.2)] + [0.3] * 5)
        driver.send_gello_delta([0, 0.1, 0, 0, 0, 0], 0.025)
        np.testing.assert_allclose(
            control.servoJ.call_args.args[0],
            [0.3 + np.deg2rad(0.2), 0.3 + np.deg2rad(0.05), 0.3, 0.3, 0.3, 0.3],
        )
        for _ in range(10):
            driver.send_gello_delta([0.1, 0, 0, 0, 0, 0], 0.1)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], 0.3 + np.deg2rad(1))
        self.assertIn("GELLO joint tracking lead limited", driver.last_target_limit_reasons)
        driver.gello_commanded_joints = None
        driver.gello_joint_step_rad = np.deg2rad([0.27, 0.2, 0.2, 0.2, 0.2, 0.2])
        two_counts_at_gain = 2 * RADIANS_PER_TICK * 1.5
        driver.send_gello_delta([two_counts_at_gain, 0, 0, 0, 0, 0], 0.10)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], 0.3 + two_counts_at_gain)
        driver.gello_commanded_joints = None
        driver.send_gello_delta([two_counts_at_gain, 0, 0, 0, 0, 0], 1 / 30)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], 0.3 + np.deg2rad(0.2))
        self.assertIn("GELLO joint speed limited", driver.last_target_limit_reasons)
        # At the J1 tuning settings, a three-count increment at 1.5× can pass at 30 Hz.
        driver.gello_commanded_joints = None
        driver.gello_joint_speed_rad_s = np.deg2rad([12, 2, 2, 2, 2, 2])
        driver.gello_joint_step_rad = np.deg2rad([0.40, 0.2, 0.2, 0.2, 0.2, 0.2])
        three_counts_at_gain = 3 * RADIANS_PER_TICK * 1.5
        driver.send_gello_delta([three_counts_at_gain, 0, 0, 0, 0, 0], 1 / 30)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], 0.3 + three_counts_at_gain)
        self.assertEqual(driver.last_target_limit_reasons, ())
        control.servoJ.reset_mock()
        for unsafe in ([-0.45, 0.0, 0.5, 0.0, 0.0, 0.0], [-0.6, 0.0, 0.1, 0.0, 0.0, 0.0]):
            model.pose.return_value = np.asarray(unsafe)
            with self.assertRaises(RuntimeError):
                driver.send_gello_delta([0.1] * 6, 0.05)
        model.pose.return_value = np.asarray(pose)
        control.isJointsWithinSafetyLimits.return_value = False
        with self.assertRaises(RuntimeError):
            driver.send_gello_delta([0.1] * 6, 0.05)
        control.servoJ.assert_not_called()
