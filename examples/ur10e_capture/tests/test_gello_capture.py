import socket
import unittest
from unittest.mock import MagicMock

import numpy as np
from ur_capture.driver import GelloDriver
from ur_capture.gello_capture import RADIANS_PER_TICK
from ur_capture.gello_capture import GelloDeltas
from ur_capture.gello_kinematics import GelloKinematics
from ur_capture.recording_gate import RecordingGate


class RecordingGateTests(unittest.TestCase):
    def test_enables_only_when_ready_and_closes_after_disconnect(self):
        gate = RecordingGate()
        self.addCleanup(gate.close)

        with socket.socket(socket.AF_UNIX) as recorder:
            recorder.settimeout(1.0)
            recorder.connect("\0" + gate.name)
            self.assertFalse(gate.poll(ready=False))
            self.assertIsNone(gate.enabled_since)
            self.assertFalse(gate.poll(ready=True))
            self.assertEqual(recorder.recv(1), b"1")
            self.assertIsNotNone(gate.enabled_since)

        self.assertTrue(gate.poll(ready=True))
        self.assertIsNone(gate.enabled_since)
        self.assertFalse(gate.poll(ready=True))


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
        driver.gello_joint_speed_rad_s = np.deg2rad([24, 2, 2, 2, 2, 2])
        driver.gello_joint_max_interval_s = np.asarray([0.034, 0.1, 0.1, 0.1, 0.1, 0.1])
        driver.gello_joint_max_lead_rad = np.deg2rad([3, 1, 1, 1, 1, 1])
        six_counts_at_gain = 6 * RADIANS_PER_TICK * 1.5
        driver.send_gello_delta([six_counts_at_gain, 0, 0, 0, 0, 0], 1 / 30)
        j1 = 0.3 + six_counts_at_gain
        np.testing.assert_allclose(control.servoJ.call_args.args[0], [j1] + [0.3] * 5)
        self.assertEqual(driver.last_target_limit_reasons, ())

        driver.send_gello_delta([0, 0.1, 0, 0, 0, 0], 0.025)
        j2 = 0.3 + np.deg2rad(0.05)
        np.testing.assert_allclose(control.servoJ.call_args.args[0], [j1, j2] + [0.3] * 4)
        driver.send_gello_delta([0.1, 0, 0, 0, 0, 0], 2.0)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], j1 + np.deg2rad(24 * 0.034))
        self.assertIn("GELLO joint speed limited", driver.last_target_limit_reasons)
        for _ in range(4):
            driver.send_gello_delta([0.1, 0, 0, 0, 0, 0], 0.034)
        np.testing.assert_allclose(control.servoJ.call_args.args[0][0], 0.3 + np.deg2rad(3))
        self.assertIn("GELLO joint tracking lead limited", driver.last_target_limit_reasons)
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

    def test_j1_carries_a_bounded_increment_only_during_continuous_motion(self):
        driver = GelloDriver(
            "unused",
            gello_joint_speed_deg_s=(18, 2, 2, 2, 2, 2),
            gello_joint_max_interval_s=(0.034, 0.10, 0.10, 0.10, 0.10, 0.10),
            gello_joint_max_lead_deg=(2, 1, 1, 1, 1, 1),
            gello_joint_carry_deg=(1, 0, 0, 0, 0, 0),
        )
        control = driver._rtde_control = MagicMock()
        receiver = driver._rtde_receive = MagicMock()
        driver.enable()
        pose = np.array([-0.6, 0.0, 0.5, 0.0, 0.0, 0.0])
        driver._current_target_pose = pose
        driver._gello_kinematics = MagicMock()
        driver._gello_kinematics.pose.return_value = pose

        def send(degrees, dt):
            receiver.getActualQ.return_value = driver.gello_commanded_joints or [0.0] * 6
            driver.send_gello_delta(np.deg2rad([degrees, 0, 0, 0, 0, 0]), dt)
            return np.rad2deg(control.servoJ.call_args.args[0][0])

        self.assertAlmostEqual(send(0.9, 1 / 30), 0.6)
        self.assertAlmostEqual(send(0.2, 1 / 30), 1.1)
        self.assertAlmostEqual(send(5.0, 1 / 30), 1.7)
        self.assertAlmostEqual(np.rad2deg(driver.gello_remaining_delta[0]), 1.0)
        self.assertAlmostEqual(send(-0.2, 1 / 30), 1.5)
        self.assertAlmostEqual(send(0.9, 1 / 30), 2.1)
        self.assertAlmostEqual(send(0.1, 0.15), 2.2)

    def test_speed_limit_bypass_keeps_tracking_lead_and_workspace_checks(self):
        driver = GelloDriver("unused", gello_speed_limit_enabled=False, gello_joint_max_lead_deg=(3,) * 6)
        control = driver._rtde_control = MagicMock()
        receiver = driver._rtde_receive = MagicMock()
        driver.enable()
        receiver.getActualQ.return_value = [0.0] * 6
        pose = np.array([-0.6, 0.0, 0.5, 0.0, 0.0, 0.0])
        driver._current_target_pose = pose
        model = driver._gello_kinematics = MagicMock()
        model.pose.return_value = pose
        delta = np.deg2rad([1, 2, -1, 1, -2, 1])
        driver.send_gello_delta(delta, 1 / 30)
        np.testing.assert_allclose(control.servoJ.call_args.args[0], delta)
        self.assertEqual(driver.last_target_limit_reasons, ())

        driver.send_gello_delta(delta, 1 / 30)
        np.testing.assert_allclose(np.rad2deg(control.servoJ.call_args.args[0]), [2, 3, -2, 2, -3, 2])
        self.assertEqual(driver.last_target_limit_reasons, ("GELLO joint tracking lead limited",))
        np.testing.assert_array_equal(driver.gello_remaining_delta, np.zeros(6))

        control.servoJ.reset_mock()
        model.pose.return_value = np.array([-0.4, 0.0, 0.5, 0.0, 0.0, 0.0])
        with self.assertRaises(RuntimeError):
            driver.send_gello_delta(-delta, 1 / 30)
        control.servoJ.assert_not_called()

    def test_wrist_settling_sends_only_the_outstanding_angle_in_small_steps(self):
        driver = GelloDriver(
            "unused",
            gello_joint_speed_deg_s=(24, 24, 24, 24, 24, 30),
            gello_joint_max_lead_deg=(3,) * 6,
            gello_joint_carry_deg=(1, 1, 1, 1, 1, 2),
            gello_speed_limit_enabled=False,
        )
        driver._rtde_control = MagicMock()
        receiver = driver._rtde_receive = MagicMock()
        driver.enable()
        receiver.getActualQ.return_value = [0.0] * 6
        pose = np.array([-0.6, 0.0, 0.5, 0.0, 0.0, 0.0])
        driver._current_target_pose = pose
        driver._gello_kinematics = MagicMock()
        driver._gello_kinematics.pose.return_value = pose

        driver.send_gello_delta(np.deg2rad([0, 0, 0, 0, 0, 5]), 1 / 30)
        np.testing.assert_allclose(np.rad2deg(driver.gello_commanded_joints), [0, 0, 0, 0, 0, 3])
        np.testing.assert_allclose(np.rad2deg(driver.gello_remaining_delta), [0, 0, 0, 0, 0, 2])
        for expected in (3.6, 4.2, 4.8, 5.0):
            receiver.getActualQ.return_value = driver.gello_commanded_joints
            driver.send_gello_delta(driver.gello_remaining_delta, 1 / 30, settling=True)
            np.testing.assert_allclose(np.rad2deg(driver.gello_commanded_joints), [0, 0, 0, 0, 0, expected])
        np.testing.assert_allclose(driver.gello_remaining_delta, 0, atol=1e-12)
