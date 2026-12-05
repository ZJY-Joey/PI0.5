"""GELLO joint following through the shared UR RTDE connection."""

import numpy as np
from teleop_ur10e_rtde.driver import UR10eRtdeDriver as BaseDriver
from teleop_ur10e_rtde.math_utils import quat_multiply_wxyz, rotvec_to_quat_wxyz

MAX_GELLO_TRACKING_ERROR_RAD = np.deg2rad(1.0)


class GelloDriver(BaseDriver):
    _gello_kinematics = None
    gello_commanded_joints = None

    def __init__(self, *args, gello_joint_speed_deg_s=(2.0,) * 6, gello_joint_step_deg=(0.2,) * 6, **kwargs):
        speeds = np.asarray(gello_joint_speed_deg_s, dtype=float)
        if speeds.shape != (6,) or not np.isfinite(speeds).all() or np.any(speeds <= 0):
            raise ValueError("GELLO 六轴速度上限必须为正的有限值")
        steps = np.asarray(gello_joint_step_deg, dtype=float)
        if steps.shape != (6,) or not np.isfinite(steps).all() or np.any(steps <= 0):
            raise ValueError("GELLO 六轴步长上限必须为正的有限值")
        self.gello_joint_speed_rad_s = np.deg2rad(speeds)
        self.gello_joint_step_rad = np.deg2rad(steps)
        super().__init__(*args, **kwargs)

    def stop_gello(self):
        try:
            self.stop_servo()
        finally:
            if self._gripper is not None:
                self._gripper._set_var("GTO", 0)

    def prepare_gello(self, actual_joints):
        from ur_capture.gello_kinematics import GelloKinematics

        self._gello_kinematics = None
        self.gello_commanded_joints = None
        model = GelloKinematics.read(self.robot_ip)
        model.verify(actual_joints, self._rtde_receive.getActualTCPPose())
        self._gello_kinematics = model

    def send_gello_delta(self, delta, dt):
        """Advance the RTDE setpoint once while bounding its lead over measured joints."""
        current = np.asarray(self._rtde_receive.getActualQ(), dtype=float)
        delta = np.asarray(delta, dtype=float)
        if (
            not self._enabled
            or current.shape != (6,)
            or delta.shape != (6,)
            or not np.isfinite(current).all()
            or not np.isfinite(delta).all()
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise RuntimeError("invalid GELLO target or UR joint feedback")
        largest = np.max(np.abs(delta))
        if largest > np.deg2rad(15):
            raise RuntimeError("GELLO 单次增量超过 15°，请重新初始化")
        # Slow input samples still obey the per-axis maximum command step.
        step_limits = np.minimum(self.gello_joint_speed_rad_s * min(dt, 0.10), self.gello_joint_step_rad)
        scale = 1.0 / max(1.0, np.max(np.abs(delta) / step_limits))
        # Referencing actual Q for every new increment would discard the part
        # of the previous accepted command the robot has yet to reach.
        reference = (
            current if self.gello_commanded_joints is None else np.asarray(self.gello_commanded_joints)
        )
        following_error = reference - current
        if np.any(np.abs(following_error) > MAX_GELLO_TRACKING_ERROR_RAD + 1e-9):
            raise RuntimeError("UR 与上一条 GELLO 指令相差超过 1°，请重新初始化")
        limited_delta = np.clip(
            scale * delta,
            -MAX_GELLO_TRACKING_ERROR_RAD - following_error,
            MAX_GELLO_TRACKING_ERROR_RAD - following_error,
        )
        joints = (reference + limited_delta).tolist()
        if self._gello_kinematics is None:
            raise RuntimeError("GELLO kinematics unavailable; initialize first")
        self._gello_kinematics.verify(current, self._rtde_receive.getActualTCPPose())
        pose = self._gello_kinematics.pose(joints)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError("UR forward kinematics unavailable")
        floor = self.downward_guard_status()["minimum_allowed_tcp_z_m"]
        if floor is not None and pose[2] < floor:
            raise RuntimeError("GELLO target below configured TCP floor")
        if not self._is_target_within_safety_limits(pose.tolist()):
            raise RuntimeError(self.last_safety_rejection_reason)
        if not self._rtde_control.isJointsWithinSafetyLimits(joints):
            raise RuntimeError("UR rejected GELLO joint target")
        prior = self.commanded_tcp_pose()
        if (
            self._rtde_control.servoJ(
                joints, 0.0, 0.0, self.servo.dt, self.servo.lookahead_time, self.servo.gain
            )
            is False
        ):
            raise RuntimeError("UR servoJ rejected GELLO joint target")
        self._current_target_pose = pose
        self.gello_commanded_joints = joints
        self._last_target_limit_reasons = []
        if np.any(np.abs(delta) > self.gello_joint_speed_rad_s * min(dt, 0.10)):
            self._last_target_limit_reasons.append("GELLO joint speed limited")
        if np.any(np.abs(delta) > self.gello_joint_step_rad):
            self._last_target_limit_reasons.append("GELLO joint step limited")
        if np.any(limited_delta != scale * delta):
            self._last_target_limit_reasons.append("GELLO joint tracking lead limited")
        inverse_prior = rotvec_to_quat_wxyz(prior[3:])
        inverse_prior[1:] *= -1
        return pose[:3] - prior[:3], quat_multiply_wxyz(rotvec_to_quat_wxyz(pose[3:]), inverse_prior)

    def send_gripper(self, closed_fraction: float, *, gello: bool = False) -> None:
        if not self.gripper.enabled or self._gripper is None:
            return
        self._gripper.move(
            closed_fraction,
            speed=0.6 if gello else self.gripper.speed,
            force=0.1 if gello else self.gripper.force,
        )
