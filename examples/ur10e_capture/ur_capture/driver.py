"""GELLO joint following through the shared UR RTDE connection."""

import os

import numpy as np
from teleop_ur10e_rtde.driver import UR10eRtdeDriver as BaseDriver
from teleop_ur10e_rtde.math_utils import quat_multiply_wxyz
from teleop_ur10e_rtde.math_utils import rotvec_to_quat_wxyz

_SLOT_J6_LIMIT_RAD = 1.1


class _SlotHomingFeedback:
    """Check the exact post-stop sample used by the scalar-only RTDE homing routine."""

    def __init__(self, receiver, target, max_joint_delta):
        self._receiver = receiver
        self._target = target
        self._limits = np.full(6, max_joint_delta, dtype=float)
        self._limits[5] = _SLOT_J6_LIMIT_RAD

    def __getattr__(self, name):
        return getattr(self._receiver, name)

    def getActualQ(self):  # noqa: N802 - RTDE interface
        actual = np.asarray(self._receiver.getActualQ(), dtype=float).reshape(-1)
        if actual.shape != (6,) or not np.isfinite(actual).all():
            raise RuntimeError(f"invalid actual joint readback: {actual!r}")
        delta = np.abs(actual - self._target)
        exceeded = np.flatnonzero(delta > self._limits)
        if exceeded.size:
            i = exceeded[0]
            raise RuntimeError(
                f"capture initialization J{i + 1} delta {delta[i]:.4f} rad exceeds {self._limits[i]:.4f} rad"
            )
        return actual


class GelloDriver(BaseDriver):
    _gello_kinematics = None
    gello_commanded_joints = None

    def __init__(
        self,
        *args,
        gello_joint_speed_deg_s=(2.0,) * 6,
        gello_joint_max_interval_s=(0.10,) * 6,
        gello_joint_max_lead_deg=(1.0,) * 6,
        gello_joint_carry_deg=(0.0,) * 6,
        gello_speed_limit_enabled=True,
        **kwargs,
    ):
        speeds = np.asarray(gello_joint_speed_deg_s, dtype=float)
        intervals = np.asarray(gello_joint_max_interval_s, dtype=float)
        leads = np.asarray(gello_joint_max_lead_deg, dtype=float)
        for name, values in (("速度上限", speeds), ("时间间隔上限", intervals), ("跟随偏差上限", leads)):
            if values.shape != (6,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"GELLO 六轴{name}必须为正的有限值")
        carry = np.asarray(gello_joint_carry_deg, dtype=float)
        if carry.shape != (6,) or not np.isfinite(carry).all() or np.any(carry < 0):
            raise ValueError("GELLO 六轴增量保留量必须为非负的有限值")
        self.gello_joint_carry_rad = np.deg2rad(carry)
        self.gello_remaining_delta = np.zeros(6)
        self.gello_joint_speed_rad_s = np.deg2rad(speeds)
        self.gello_speed_limit_enabled = gello_speed_limit_enabled
        self.gello_joint_max_interval_s = intervals
        self.gello_joint_max_lead_rad = np.deg2rad(leads)
        super().__init__(*args, **kwargs)

    def initialize_capture_pose(self, joints, *, max_joint_delta, **kwargs):
        """Only slot inference with the default 1 rad limit opts into the J6 allowance."""
        receiver = self._rtde_receive
        if os.environ.get("PI05_SLOT_HOMING") != "1" or max_joint_delta != 1.0 or receiver is None:
            return super().initialize_capture_pose(joints, max_joint_delta=max_joint_delta, **kwargs)

        # Keep the base driver's servo stop, controller safety check, moveJ and final tolerance.
        # A separate preflight read could differ from the joint sample taken after servoStop.
        target = np.asarray(joints, dtype=float).reshape(-1).copy()
        try:
            self._rtde_receive = _SlotHomingFeedback(receiver, target, max_joint_delta)
            return super().initialize_capture_pose(target, max_joint_delta=_SLOT_J6_LIMIT_RAD, **kwargs)
        finally:
            self._rtde_receive = receiver

    def stop_gello(self):
        self.gello_remaining_delta.fill(0)
        try:
            self.stop_servo()
        finally:
            if self._gripper is not None:
                self._gripper._set_var("GTO", 0)

    def prepare_gello(self, actual_joints):
        from ur_capture.gello_kinematics import GelloKinematics

        self._gello_kinematics = None
        self.gello_commanded_joints = None
        self.gello_remaining_delta.fill(0)
        model = GelloKinematics.read(self.robot_ip)
        model.verify(actual_joints, self._rtde_receive.getActualTCPPose())
        self._gello_kinematics = model

    def rebase_gello(self):
        """Rebase a previously calibrated leader at the stopped current pose, without homing."""
        if self._gello_kinematics is None:
            raise RuntimeError("GELLO was not calibrated at initialization")
        receiver = self._rtde_receive
        joints = np.asarray(receiver.getActualQ(), dtype=float)
        velocity = np.asarray(receiver.getActualQd(), dtype=float)
        if (joints.shape != (6,) or velocity.shape != (6,) or not np.isfinite([joints, velocity]).all()
                or np.max(np.abs(velocity)) > 0.01):
            raise RuntimeError("cannot rebase GELLO while moving or without valid joints")
        self._gello_kinematics.verify(joints, receiver.getActualTCPPose())
        self.gello_commanded_joints = joints.tolist()
        self.gello_remaining_delta.fill(0)

    def send_gello_delta(self, delta, dt, *, settling=False, workspace=None, recap_controller_x=False):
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
        # Retry a small clipped part only when the next input is still moving in
        # the same direction. A pause or reversal cancels that outstanding motion.
        if dt <= 0.10 and not settling:
            same_direction = delta * self.gello_remaining_delta > 0
            delta = delta + np.where(same_direction, self.gello_remaining_delta, 0)
        speed_scale = 1.0
        if self.gello_speed_limit_enabled or settling:
            # Cap elapsed time so that an idle period cannot buy a large first step.
            step_limits = self.gello_joint_speed_rad_s * np.minimum(dt, self.gello_joint_max_interval_s)
            if settling:
                step_limits = np.minimum(step_limits, np.deg2rad(0.6))
            speed_scale = 1.0 / max(1.0, np.max(np.abs(delta) / step_limits))
        rate_limited_delta = speed_scale * delta
        # Referencing actual Q for every new increment would discard the part
        # of the previous accepted command the robot has yet to reach.
        reference = (
            current if self.gello_commanded_joints is None else np.asarray(self.gello_commanded_joints)
        )
        following_error = reference - current
        if np.any(np.abs(following_error) > self.gello_joint_max_lead_rad + 1e-9):
            joint = int(np.argmax(np.abs(following_error) / self.gello_joint_max_lead_rad))
            raise RuntimeError(
                f"J{joint + 1} 跟随误差 {np.rad2deg(abs(following_error[joint])):.2f}° 超过 "
                f"{np.rad2deg(self.gello_joint_max_lead_rad[joint]):g}°，请重新初始化"
            )
        limited_delta = np.clip(
            rate_limited_delta,
            -self.gello_joint_max_lead_rad - following_error,
            self.gello_joint_max_lead_rad - following_error,
        )
        joints = (reference + limited_delta).tolist()
        if self._gello_kinematics is None:
            raise RuntimeError("GELLO kinematics unavailable; initialize first")
        self._gello_kinematics.verify(current, self._rtde_receive.getActualTCPPose())
        pose = self._gello_kinematics.pose(joints)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise RuntimeError("UR forward kinematics unavailable")
        if workspace is not None and (np.any(pose[:3] < workspace[:, 0]) or np.any(pose[:3] > workspace[:, 1])):
            raise RuntimeError("GELLO target outside requested workspace")
        floor = self.downward_guard_status()["minimum_allowed_tcp_z_m"]
        if floor is not None and pose[2] < floor:
            raise RuntimeError("GELLO target below configured TCP floor")
        # Only the confirmed RECAP operator uses the controller's X envelope.
        # Do not mutate the shared driver limit, even temporarily.
        if recap_controller_x:
            if recap_controller_x is not True or self.max_tcp_x_m != -0.5:
                raise RuntimeError("RECAP cannot override a configured TCP X boundary")
            if settling or not self.gello_speed_limit_enabled or not self.check_safety_limits:
                raise RuntimeError("RECAP manual control requires normal speed and safety checks")
            check_pose = getattr(self._rtde_control, "isPoseWithinSafetyLimits", None)
            if not callable(check_pose) or not check_pose(pose.tolist()):
                raise RuntimeError("UR did not approve GELLO TCP pose")
        elif not self._is_target_within_safety_limits(pose.tolist()):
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
        self.gello_remaining_delta = np.clip(
            delta - limited_delta, -self.gello_joint_carry_rad, self.gello_joint_carry_rad
        )
        self._last_target_limit_reasons = []
        if speed_scale < 1:
            self._last_target_limit_reasons.append(
                "GELLO J6 settle step limited" if settling else "GELLO joint speed limited"
            )
        if np.any(limited_delta != rate_limited_delta):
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
