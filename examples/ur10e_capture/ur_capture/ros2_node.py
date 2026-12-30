from __future__ import annotations

import json
import math
import os
import secrets
from dataclasses import replace
import threading
import time
from typing import Optional

import numpy as np
from teleop_ur10e_rtde.driver import RobotiqGripperConfig
from teleop_ur10e_rtde.driver import RtdeServoConfig
from teleop_ur10e_rtde.execution_feedback import AppliedActionFeedbackTracker
from teleop_ur10e_rtde.math_utils import quat_angle_rad_wxyz
from scipy.spatial.transform import Rotation
from teleop_ur10e_rtde.math_utils import quat_wxyz_to_rotvec
from teleop_ur10e_rtde.math_utils import rotvec_to_quat_wxyz
from teleop_ur10e_rtde.ros2_node import LatestTarget
from teleop_ur10e_rtde.ros2_node import TeleopGate
from teleop_ur10e_rtde.ros2_node import parse_args

from ur_capture.driver import GelloDriver
from ur_capture.gello_capture import GELLO_DELTA_TOPIC
from ur_capture.gello_capture import GELLO_QUEUE_DEPTH
from ur_capture.gello_capture import MAX_DELTA_TICKS
from ur_capture.gello_capture import RADIANS_PER_TICK
from ur_capture.gello_capture import trigger_closure
from ur_capture.gello_capture import trigger_fraction
from ur_capture.policy_timing import aligned_offset
from ur_capture.recording_gate import RecordingGate
from ur_capture.recap_control import RecapControl
from ur_capture import servo_rtc


def _require_ros2():
    try:
        from geometry_msgs.msg import PoseStamped
        import rclpy
        from std_msgs.msg import Float32
        from std_msgs.msg import Int64MultiArray
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
    except ImportError as exc:
        raise RuntimeError(
            "ROS2 Python packages are required. Source your ROS2 workspace before running this backend."
        ) from exc
    return rclpy, PoseStamped, Float32, Int64MultiArray, String, Trigger


def main() -> None:
    args = parse_args()
    if args.speed <= 0:
        raise ValueError("--speed must be positive")
    if args.max_speed <= 0:
        raise ValueError("--max-speed must be positive")
    if args.speed > args.max_speed:
        raise ValueError(f"--speed {args.speed:.3f} exceeds --max-speed {args.max_speed:.3f}")
    if args.acceleration <= 0:
        raise ValueError("--acceleration must be positive")
    if args.max_acceleration <= 0:
        raise ValueError("--max-acceleration must be positive")
    if args.acceleration > args.max_acceleration:
        raise ValueError(
            f"--acceleration {args.acceleration:.3f} exceeds --max-acceleration {args.max_acceleration:.3f}"
        )
    if args.dt <= 0:
        raise ValueError("--dt must be positive")
    if args.max_position_delta <= 0:
        raise ValueError("--max-position-delta must be positive")
    if args.max_angular_delta <= 0:
        raise ValueError("--max-angular-delta must be positive")
    if not np.isfinite(args.max_downward_delta):
        raise ValueError("--max-downward-delta must be finite")
    if args.stale_after <= 0:
        raise ValueError("--stale-after must be positive")
    if args.training_telemetry_rate <= 0:
        raise ValueError("--training-telemetry-rate must be positive")
    if args.capture_init_service:
        initial_joints = np.asarray(args.initial_joints, dtype=float).reshape(-1)
        if initial_joints.shape != (6,) or not np.isfinite(initial_joints).all():
            raise ValueError("--capture-init-service requires six finite --initial-joints")
        if not 0 < args.initial_joint_speed <= 0.25:
            raise ValueError("--initial-joint-speed must be in (0, 0.25]")
        if not 0 < args.initial_joint_acceleration <= 0.50:
            raise ValueError("--initial-joint-acceleration must be in (0, 0.50]")
        if args.initial_max_joint_delta <= 0 or args.initial_joint_tolerance <= 0:
            raise ValueError("initial joint delta/tolerance must be positive")
        if not 0 <= args.initial_gripper_open_max_pos <= 255:
            raise ValueError("--initial-gripper-open-max-pos must be in [0, 255]")
    rclpy, PoseStamped, Float32, Int64MultiArray, String, Trigger = _require_ros2()
    from rclpy.node import Node

    policy_period = 1 / 30
    policy_max_tracking_error_m = float(
        os.environ.get("POLICY_MAX_TRACKING_ERROR_M", f"{max(args.max_position_delta * 2.5, 0.12):.3f}")
    )
    if not np.isfinite(policy_max_tracking_error_m) or policy_max_tracking_error_m <= 0:
        raise ValueError("POLICY_MAX_TRACKING_ERROR_M must be a positive finite number")

    gello_joint_gains = np.array([float(os.environ.get(f"GELLO_J{i}_GAIN", "1")) for i in range(1, 7)])
    if not np.isfinite(gello_joint_gains).all() or np.any(gello_joint_gains <= 0):
        raise ValueError("GELLO 六轴增量倍率必须为正的有限值")

    gello_carry_disabled = os.environ.get("GELLO_DISABLE_CARRY") != "0"
    settle_gello_j6 = not gello_carry_disabled and os.environ.get("GELLO_J6_SETTLE_REMAINDER") == "1"
    gello_carry_deg = (
        [0.0] * 6
        if gello_carry_disabled
        else [float(os.environ.get(f"GELLO_J{i}_CARRY_DEG", "0")) for i in range(1, 7)]
    )
    if settle_gello_j6:
        gello_carry_deg[5] = 2.0

    target = LatestTarget()
    lock = threading.Lock()

    class UR10eTeleopNode(Node):
        def __init__(self) -> None:
            super().__init__("teleop_ur10e_rtde")
            self.teleop_gate = TeleopGate()
            self.capture_init_requested = False
            self.teleop_source = "avp"
            self.recording_gate = None
            self.recording_requested = False
            self.gello_signs = None
            self.gello_delta = None
            self.gello_pending_delta = False
            self.gello_settling = False
            self.gello_sample_seq = -1
            self.gello_last_motion_sample = 0.0
            self.gello_since = 0.0
            self.gello_last_sample = 0.0
            self.gello_trigger_open = False
            self.gello_period = args.dt
            self.capture_init_seq = 0
            self.capture_init_state = "idle"
            self.capture_init_error = ""
            self.policy_session = None
            self.timed = None
            self.recap = None
            self.policy_block = None
            self.policy_next = None
            self.policy_prefetch = None
            self.policy_sequence = 0
            self.policy_stop = False
            self.policy_final = False
            self.policy_ack = self.create_publisher(String, "Policy_Execution/ack", 10)
            self.create_subscription(String, "Policy_Execution/command", self._on_policy_command, 10)
            self.create_service(Trigger, "Policy_Execution/start", self._start_policy)
            self.create_service(Trigger, "Policy_Execution/start_recap", self._start_recap)
            self.create_service(Trigger, "Policy_Execution/state", self._read_policy_state)
            self.create_subscription(PoseStamped, args.topic, self._on_pose, 10)
            if args.enable_gripper:
                self.create_subscription(Float32, args.gripper_topic, self._on_gripper, 10)
            self.training_telemetry_publisher = (
                self.create_publisher(String, args.training_telemetry_topic, 100)
                if args.training_telemetry_topic
                else None
            )
            self.capture_init_service = (
                self.create_service(
                    Trigger,
                    args.capture_init_service,
                    self._on_capture_init_request,
                )
                if args.capture_init_service
                else None
            )

            if args.capture_init_service:
                self.create_service(
                    Trigger, args.capture_init_service + "_Gello", self._on_gello_init_request
                )
                self.create_service(
                    Trigger, args.capture_init_service + "_Gello_Record", self._on_record_init_request
                )
                self.create_subscription(
                    Int64MultiArray, GELLO_DELTA_TOPIC, self._on_gello_sample, GELLO_QUEUE_DEPTH
                )

        def _on_gello_init_request(self, request, response):
            return self._on_capture_init_request(request, response, source="gello")

        def _on_record_init_request(self, request, response):
            return self._on_capture_init_request(request, response, source="gello", recording=True)

        def _on_gello_sample(self, message):
            data = message.data
            if len(data) != 10:
                return
            sampled = data[1] * 1e-9
            if sampled <= self.gello_last_sample or not 0 <= time.monotonic() - sampled <= args.stale_after:
                return
            self.gello_last_sample = sampled
            self.gello_trigger_open = trigger_fraction(data[9]) == 0.0
            if (
                self.teleop_source != "gello"
                or self.capture_init_state not in ("ready", "waiting_for_leader")
                or data[0] != self.capture_init_seq
                or sampled < self.gello_since
            ):
                return
            if target.pose_time and (
                sampled <= target.pose_time or sampled - target.pose_time > args.stale_after
            ):
                return
            sequence = data[2]
            ticks = np.asarray(data[3:9], dtype=np.int64)
            moving = np.any(ticks != 0)
            error = None
            if sequence != self.gello_sample_seq + 1:
                error = "GELLO 增量序号不连续，请重新初始化"
            elif sequence == 0 and (moving or not self.gello_trigger_open):
                error = "GELLO 初值采样无效，请松开扳机后重新初始化"
            elif np.any((ticks < -MAX_DELTA_TICKS) | (ticks > MAX_DELTA_TICKS)):
                error = "GELLO 单次增量超过 15°，请重新初始化"
            elif moving and self.gello_pending_delta:
                error = "上一帧 GELLO 增量尚未发送，跟随已停止，请重新初始化"
            if error is not None:
                driver.stop_gello()
                self.fail_capture_initialization(error)
                return

            if sequence == 0:
                try:
                    joints = driver.read_actual_state(include_extended=True).get("actual_q")
                except (RuntimeError, ValueError) as exc:
                    self.fail_capture_initialization(f"等待 GELLO 后无法确认 UR 起点：{exc}")
                    return
                if (
                    joints is None
                    or joints.shape != (6,)
                    or not np.isfinite(joints).all()
                    or np.max(np.abs(joints - initial_joints)) > args.initial_joint_tolerance
                ):
                    self.fail_capture_initialization("等待 GELLO 期间 UR 已偏离采集起点，请重新按 q")
                    return

            self.gello_sample_seq = sequence
            if self.recording_gate is not None:
                enabled = self.recording_gate.enabled_since
                # Each delta spans two samples. Drop the interval crossing activation too.
                if enabled is None or target.pose_time < enabled:
                    self.gello_last_motion_sample = sampled
                    target.pose_time = sampled
                    self.teleop_gate.arm()  # Report a valid zero to the existing start-pose validator.
                    self.capture_init_state = "ready"
                    return
            if moving:
                self.gello_delta = self.gello_signs * gello_joint_gains * ticks * RADIANS_PER_TICK
                self.gello_pending_delta = True
                self.gello_settling = False
                self.gello_period = sampled - self.gello_last_motion_sample
                self.gello_last_motion_sample = sampled
                target.pose_seq += 1
            elif sequence == 0:
                self.gello_last_motion_sample = sampled
            elif (
                settle_gello_j6
                and not self.gello_pending_delta
                and action_feedback.ready_for_command
                and time.monotonic() - self.gello_last_motion_sample <= 0.25
                and abs(driver.gello_remaining_delta[5]) > 1e-6
            ):
                # Only service the bounded wrist remainder on a fresh zero-motion sample.
                self.gello_delta = np.zeros(6)
                self.gello_delta[5] = driver.gello_remaining_delta[5]
                self.gello_pending_delta = True
                self.gello_settling = True
                self.gello_period = sampled - target.pose_time
                target.pose_seq += 1
            target.gripper_position = trigger_closure(data[9])
            target.pose_time = sampled
            self.teleop_gate.arm()
            self.capture_init_state = "ready"

        def _on_capture_init_request(self, request, response, *, source="avp", recording=False):
            del request
            if self.policy_session is not None:
                response.success = False
                response.message = "Stop policy execution before requesting initialization"
                return response
            if self.capture_init_requested or self.capture_init_state == "moving":
                response.success = False
                response.message = f"capture initialization busy: {self.capture_init_state}"
                return response
            self.recording_requested = recording
            self.capture_init_requested = True
            response.success = True
            self.teleop_source = source
            response.message = str(self.capture_init_seq + 1)
            return response

        def take_capture_init_request(self) -> bool:
            if not self.capture_init_requested:
                return False
            self.capture_init_requested = False
            self.capture_init_seq += 1
            self.capture_init_state = "moving"
            self.capture_init_error = ""
            return True

        def _policy_feedback(self):
            receiver = driver._rtde_receive
            if receiver is None or not receiver.isConnected() or receiver.getSafetyMode() not in (1, 2):
                raise RuntimeError("UR feedback disconnected or safety mode disallows motion")
            stamp = receiver.getTimestamp()
            pose = np.asarray(receiver.getActualTCPPose(), dtype=float)
            if not np.isfinite(stamp) or pose.shape != (6,) or not np.isfinite(pose).all():
                raise RuntimeError("Invalid UR pose feedback")
            return stamp, pose

        def _start_recap(self, request, response):
            if args.skip_robot_safety_check or not args.enable_gripper:
                response.message = "RECAP requires the normal robot checks and the gripper"
                return response
            signs = np.array([int(os.environ.get(f"GELLO_J{i}_SIGN", "0")) for i in range(1, 7)])
            result = self._start_policy(request, response)
            if result.success:
                self.recap = RecapControl(
                    driver, lambda kind, **fields: self._reply_policy(self.policy_sequence, kind=kind, **fields),
                    gello_joint_gains, signs, args.stale_after, args.gripper_min_interval,
                    offer_controller_x=(os.environ.get("PI05_RECAP_CONTROLLER_X") == "1" and args.max_tcp_x == -0.5),
                )
                result.message = json.dumps({**json.loads(result.message), "recap": 1})
            return result

        def _start_policy(self, request, response):
            if (self.policy_session is not None or self.capture_init_requested
                    or self.capture_init_state != "waiting_for_leader"):
                response.message = "Run init.sh with GELLO input stopped before starting policy execution"
                return response
            try:
                self._policy_feedback()
                applied = driver.read_applied_action()["gripper_status"]
                if applied["STA"] != 3 or applied["FLT"] != 0:
                    raise RuntimeError("Gripper must be activated and fault-free")
                driver.stop_servo()
            except Exception as exc:
                response.message = str(exc)
                return response
            self.disarm_for_initialization()
            self.teleop_source = "policy"
            self.capture_init_state = "policy"
            self.policy_session = secrets.token_hex(16)
            self.policy_sequence = 0
            self.policy_stop = False
            self.policy_final = False
            self.policy_previous_stamp = -np.inf
            self.policy_executed = 0
            self.policy_max_steps = None
            self.policy_grip = int(applied["PRE"])
            self.policy_heartbeat = time.monotonic()
            self.policy_idle_deadline = time.monotonic() + 3
            self.policy_original_servo = driver.servo
            driver.servo = replace(driver.servo, dt=policy_period)
            response.success = True
            response.message = json.dumps({
                "version": 2,
                "session": self.policy_session,
                "rtc_prefix": True,
                "rtc_scheduled_handoff": True,
                "rtc_adaptive_handoff": True,
                "rtc_servo_60hz": True,
                "cbr_queue": True,
                "policy_final_block": True,
            })
            return response

        def _read_policy_state(self, request, response):
            if self.policy_session is None or self.policy_block is not None:
                response.message = "Policy session is not waiting for an observation"
                return response
            try:
                _, pose = self._policy_feedback()
                capture = time.monotonic()
                grip = driver.read_gripper_actual_position()["open_positive"]
                response.message = json.dumps({"state": [*pose, grip], "capture": capture}, allow_nan=False)
                response.success = True
            except Exception as exc:
                response.message = str(exc)
            return response

        def _reply_policy(self, sequence, *, kind, **data):
            msg = String()
            msg.data = json.dumps(
                {"session": self.policy_session, "seq": sequence, "kind": kind, **data},
                allow_nan=False,
            )
            self.policy_ack.publish(msg)

        def _activate_policy_plan(self, plan, now, *, handoff):
            seq, capture, anchor, horizon, steps, lead, workspace, handoff_delay, final, adaptive = plan
            elapsed = now - anchor
            if adaptive and handoff:
                offset = aligned_offset(self.policy_prefetch[2], self.policy_index, len(horizon))
            elif handoff_delay is not None:
                if not handoff or self.policy_prefetch is None or self.policy_prefetch[:2] != (anchor, handoff_delay):
                    raise RuntimeError("RTC prediction does not match the scheduled handoff")
                if abs(elapsed - handoff_delay * policy_period) > policy_period:
                    raise RuntimeError("RTC handoff missed the scheduled action tick")
                # The old block executed these committed actions while inference ran.
                offset = handoff_delay
            else:
                if not 0 <= now - capture <= args.stale_after or elapsed < 0:
                    raise RuntimeError("Policy observation expired at the handoff")
                offset = math.floor(elapsed / policy_period) if handoff else 0
            block = horizon[offset:] if adaptive else horizon[offset:offset + steps]
            if adaptive and self.policy_max_steps is not None:
                remaining = self.policy_max_steps - self.policy_executed
                block = block[:remaining]
                final = remaining <= min(steps, len(block))
            if (adaptive and not len(block)) or (not adaptive and len(block) != steps):
                raise RuntimeError("Policy horizon does not contain enough steps after time alignment")
            if workspace is not None and (
                np.any(block[:, :3] < workspace[:, 0]) or np.any(block[:, :3] > workspace[:, 1])
            ):
                raise RuntimeError("Policy waypoint exceeds the requested workspace")
            start_event = None
            if adaptive:
                expected = handoff_delay or 0
                start_event = {
                    "d_est": expected,
                    "d_actual": offset,
                    "delay_underestimated": offset > expected,
                    "delay_overrun_ticks": max(0, offset - expected),
                }
                if handoff and self.policy_index:
                    previous = self.policy_block[self.policy_index - 1]
                    start_event["jump_mm"] = float(np.linalg.norm(block[0, :3] - previous[:3]) * 1000)
                    rotation = Rotation.from_rotvec(block[0, 3:6]) * Rotation.from_rotvec(previous[3:6]).inv()
                    start_event["jump_deg"] = float(np.rad2deg(rotation.magnitude()))
            self.policy_sequence = seq
            self.policy_block = block
            self.policy_prefetch = None
            self.policy_horizon = horizon
            self.policy_offset = offset
            self.policy_lead = lead
            self.policy_target_steps = min(steps, len(block))
            self.policy_adaptive = adaptive
            self.policy_start_event = start_event
            self.policy_final = final
            self.policy_workspace = workspace
            self.policy_index = 0
            self.policy_due = now
            self.policy_capture = capture
            if not adaptive:
                self._reply_policy(seq, kind="started", offset=offset, steps=steps)

        def _on_policy_command(self, msg):
            try:
                command = json.loads(msg.data)
            except ValueError:
                return
            if (not isinstance(command, dict) or self.policy_session is None
                    or command.get("session") != self.policy_session):
                return
            now = time.monotonic()
            kind = command.get("kind")
            if kind == "stop":
                self.policy_stop = True
            elif kind == "heartbeat":
                self.policy_heartbeat = now
                if self.recap is not None and self.recap.mode == "hold":
                    self.recap.emit("holding")
            elif self.recap is not None and not self.policy_stop and kind in ("hold", "manual"):
                try:
                    if now - self.policy_heartbeat > args.stale_after:
                        raise RuntimeError("manual heartbeat lost")
                    if kind == "hold":
                        if self.policy_block is None:
                            raise RuntimeError("no active block for takeover")
                        self.policy_block = self.policy_next = self.policy_prefetch = None
                        self.timed = None
                        self.recap.hold(self.policy_workspace)
                        driver.servo = replace(self.policy_original_servo, dt=policy_period)
                    else:
                        if self.policy_max_steps is None or self.policy_executed >= self.policy_max_steps:
                            raise RuntimeError("manual step budget exhausted")
                        stamp, pose = self._policy_feedback()
                        if stamp <= self.policy_previous_stamp:
                            raise RuntimeError("stale manual feedback")
                        self.policy_previous_stamp = stamp
                        self.recap.human(command, stamp, pose)
                        self.policy_executed += 1
                except Exception as exc:
                    self.policy_stop = True
                    self._reply_policy(self.policy_sequence, kind="error", error=str(exc))
            elif kind == "execute":
                if self.recap is not None and self.recap.mode != "model":
                    return
                seq = command.get("seq")
                if self.policy_stop or self.policy_next is not None or seq != self.policy_sequence + 1:
                    return
                try:
                    capture = float(command["capture"])
                    anchor = float(command["anchor"])
                    actions = np.asarray(command["actions"], dtype=float)
                    steps = command["steps"]
                    lead = command["lead"]
                    final = bool(command.get("final", False))
                    handoff_delay = command.get("handoff_delay")
                    adaptive = command.get("adaptive_handoff", False)
                    max_steps = command.get("max_steps")
                    if type(adaptive) is not bool or (
                        self.policy_block is not None and adaptive != self.policy_adaptive
                    ):
                        raise ValueError("Invalid or changed policy handoff mode")
                    bounds = command.get("workspace")
                    workspace = None if bounds is None else np.asarray(bounds, dtype=float)
                    min_lead = 0 if final else 1
                    if (actions.shape != (50, 7) or not np.isfinite(actions).all()
                            or type(steps) is not int or type(lead) is not int
                            or not 1 <= steps <= 50 or not min_lead <= lead <= steps):
                        raise ValueError("Invalid policy action horizon or execution length")
                    if workspace is not None and (workspace.shape != (3, 2) or not np.isfinite(workspace).all()
                                                  or np.any(workspace[:, 0] >= workspace[:, 1])):
                        raise ValueError("Invalid policy workspace")
                    if handoff_delay is not None and (
                        type(handoff_delay) is not int or not 1 <= handoff_delay <= len(actions) - (0 if adaptive else steps)
                        or self.policy_prefetch is None or self.policy_prefetch[:2] != (anchor, handoff_delay)
                    ):
                        raise ValueError("RTC prediction does not match the scheduled handoff")
                    if adaptive:
                        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
                            raise ValueError("Invalid policy step limit")
                        if self.policy_block is None:
                            self.policy_max_steps = max_steps
                        elif handoff_delay is None or not self.policy_adaptive or max_steps != self.policy_max_steps:
                            raise ValueError("Adaptive handoff must match the active policy session")
                    control_hz = command.get("control_hz", 30)
                    native = command.get("cbr_queue", False)
                    if type(native) is not bool:
                        raise ValueError("Invalid CBR mode")
                    if native or control_hz == servo_rtc.CONTROL_HZ:
                        scheduler = servo_rtc.CbrRTC if native else servo_rtc.ServoRTC
                        expected_steps = 15 if native else servo_rtc.FIRST_TICKS // 2
                        expected_lead = (handoff_delay or 4) if native else servo_rtc.PREFIX
                        if (not adaptive or final or steps != expected_steps or lead != expected_lead
                                or control_hz != scheduler.hz
                                or not 0 <= now - anchor <= now - capture < args.stale_after):
                            raise ValueError("Invalid or stale CBR RTC command")
                        self._submit_timed(seq, actions, capture, anchor, handoff_delay, workspace, now, scheduler)
                        return
                    if control_hz != 30 or self.timed is not None:
                        raise ValueError("Invalid or changed policy control frequency")
                    is_adaptive_handoff = adaptive and self.policy_block is not None
                    # An adaptive result is aligned by executed ticks and expires with the action horizon.
                    max_age = len(actions) * policy_period if is_adaptive_handoff else args.stale_after
                    if not 0 <= now - anchor <= now - capture < max_age:
                        if is_adaptive_handoff:
                            self.policy_prefetch = None
                            self._reply_policy(seq, kind="discarded", reason="stale_observation")
                            return
                        raise ValueError("Policy observation expired before backend execution")
                    plan = (seq, capture, anchor, actions, steps, lead, workspace, handoff_delay, final, adaptive)
                    if self.policy_block is None:
                        self._activate_policy_plan(plan, now, handoff=False)
                        self.policy_heartbeat = now
                    else:
                        self.policy_next = plan
                except (KeyError, TypeError, ValueError, RuntimeError, TimeoutError, ImportError) as exc:
                    self._reply_policy(seq, kind="error", error=str(exc))
                    self.policy_stop = True

        def _submit_timed(self, seq, actions, capture, anchor, delay, workspace, now, scheduler):
            if workspace is not None and (
                np.any(actions[:, :3] < workspace[:, 0]) or np.any(actions[:, :3] > workspace[:, 1])
            ):
                raise ValueError("Policy waypoint exceeds the requested workspace")
            if self.policy_block is None:
                if seq != 1 or delay is not None:
                    raise ValueError("Invalid initial CBR plan")
                start = np.r_[driver.commanded_tcp_pose(), 1 - 2 * self.policy_grip / 255]
                if scheduler is servo_rtc.CbrRTC:
                    # Reject a bad start before the original queue applies its velocity clamp.
                    self._checked_step(actions[0], start[:6], policy_period)
                    self.timed = scheduler(start, actions, capture, self.policy_max_steps, stale_after=args.stale_after)
                else:
                    self.timed = scheduler(start, actions, capture, self.policy_max_steps)
                self.policy_adaptive = True
                self.policy_workspace = workspace
                self.policy_due = self.policy_heartbeat = now
                driver.servo = replace(
                    self.policy_original_servo, dt=1 / scheduler.hz, gain=servo_rtc.SERVO_GAIN
                )
            else:
                if not isinstance(self.timed, scheduler) or not np.array_equal(workspace, self.policy_workspace):
                    raise ValueError("Changed RTC settings during execution")
                self.timed.accept(seq, actions, capture, anchor, now)
            self.policy_prefetch = None
            self.policy_sequence = seq
            self.policy_block = actions

        def _tick_timed(self, now):
            plan = self.timed
            if plan.finished:
                if self.recap is not None and self.recap.pending is not None:
                    raise RuntimeError("Final waypoint unconfirmed")
                self._reply_policy(self.policy_sequence, kind="complete", steps=self.policy_executed)
                self._end_policy()
                return
            chunk = plan.active
            if now - chunk.capture >= 50 * policy_period:
                raise RuntimeError("Policy action horizon expired")
            stamp, actual = self._policy_feedback()
            if stamp <= self.policy_previous_stamp:
                raise RuntimeError("Stale UR feedback")
            self.policy_previous_stamp = stamp
            capture = time.monotonic()
            prefix = plan.request(capture)
            if prefix is not None:
                grip = driver.read_gripper_actual_position()["open_positive"]
                self.policy_prefetch = (capture, len(prefix), plan.tick)
                self._reply_policy(
                    self.policy_sequence, kind="prefetch", state=[*actual, grip], capture=capture,
                    previous_actions=prefix.tolist(), inference_delay=len(prefix),
                )
            # RECAP records 30 Hz with either servo clock.
            sample = plan.hz == 30 or plan.tick % 2 == 1
            action, index = plan.next_target()
            dispatch, observation = self._dispatch_waypoint(action, actual, 1 / plan.hz, sample)
            if plan.tick == chunk.start:
                self._reply_policy(
                    chunk.seq, kind="started", offset=chunk.offset, control_tick=plan.tick,
                    lead_ticks=chunk.lead, elapsed_ticks=chunk.elapsed,
                    servo_gain=driver.servo.gain, blend_ticks=len(servo_rtc.BLEND_WEIGHTS),
                    delay_overrun_ticks=max(0, chunk.elapsed - chunk.lead),
                    backend_latency_ms=round(chunk.latency_ms, 2),
                    capture_to_dispatch_ms=round((dispatch - chunk.capture) * 1000, 2),
                )
            if sample:
                if self.recap is not None:
                    self.recap.dispatched(observation, dispatch, chunk.seq, index, stamp)
                self.policy_executed += 1
            plan.advance()
            # Anchor to the monotonic clock to avoid accumulating ROS polling overhead.
            self.policy_due += 1 / plan.hz

        def _end_policy(self):
            try:
                driver.stop_servo()
                if self.recap is not None:
                    self.recap.emit("closed", count=self.recap.count, dropped=int(self.recap.pending is not None))
            finally:
                self.recap = None
                self.timed = None
                driver.servo = self.policy_original_servo
                self.policy_session = None
                self.policy_block = None
                self.policy_next = None
                self.policy_prefetch = None
                self.policy_final = False
                self.capture_init_state = "idle"

        @staticmethod
        def _checked_step(action, command, period):
            delta = action[:3] - command[:3]
            rotation = Rotation.from_rotvec(action[3:6]) * Rotation.from_rotvec(command[3:6]).inv()
            # Use the backend's motion envelope, rejecting rather than clipping absolute targets.
            xyz_limit = min(args.max_target_step, args.max_position_delta) if args.max_target_step > 0 else args.max_position_delta
            rot_limit = min(args.max_angular_step, args.max_angular_delta) if args.max_angular_step > 0 else args.max_angular_delta
            if period < policy_period:
                xyz_limit = min(xyz_limit * period / policy_period, 0.0075)
                rot_limit = min(rot_limit * period / policy_period, math.radians(2.25))
            if args.max_target_speed > 0:
                xyz_limit = min(xyz_limit, args.max_target_speed * period)
            if args.max_angular_speed > 0:
                rot_limit = min(rot_limit, args.max_angular_speed * period)
            step_err = float(np.linalg.norm(delta))
            rot_err = float(rotation.magnitude())
            if step_err > xyz_limit or rot_err > rot_limit:
                raise RuntimeError(
                    f"Policy waypoint exceeds the backend's per-step motion envelope "
                    f"(step={step_err * 1000:.1f} mm > {xyz_limit * 1000:.1f} mm or "
                    f"rot={rot_err:.3f} rad > {rot_limit:.3f} rad)"
                )
            return delta, rotation

        def _dispatch_waypoint(self, action, actual, period, sample):
            workspace = self.policy_workspace
            if workspace is not None and (np.any(actual[:3] < workspace[:, 0])
                                          or np.any(actual[:3] > workspace[:, 1])):
                raise RuntimeError("Actual TCP is outside the requested workspace")
            delta, rotation = self._checked_step(action, driver.commanded_tcp_pose(), period)
            tracking_err = float(np.linalg.norm(action[:3] - actual[:3]))
            if tracking_err > policy_max_tracking_error_m:
                raise RuntimeError(
                    f"UR TCP tracking error exceeds the backend's tracking envelope "
                    f"({tracking_err * 1000:.1f} mm > {policy_max_tracking_error_m * 1000:.1f} mm; "
                    f"target={np.round(action[:3], 4).tolist()}, actual={np.round(actual[:3], 4).tolist()})"
                )
            observation = None
            if self.recap is not None:
                if self.recap.pending is not None:
                    raise RuntimeError("preceding waypoint unconfirmed")
                if sample:
                    observation = self.recap.observe(actual)
            dispatch = time.monotonic()
            if dispatch - self.policy_due > period:
                raise RuntimeError("Policy backend missed a servo deadline")
            if not driver.send_relative_pose(delta, rotation.as_quat()[[3, 0, 1, 2]]):
                raise RuntimeError(driver.last_safety_rejection_reason or "UR rejected policy waypoint")
            target = driver.commanded_tcp_pose()
            error = Rotation.from_rotvec(action[3:6]) * Rotation.from_rotvec(target[3:6]).inv()
            if np.linalg.norm(action[:3] - target[:3]) > 1e-6 or error.magnitude() > 1e-6:
                raise RuntimeError("Backend limited the requested policy waypoint")
            closure = float(np.clip((1 - action[6]) / 2, 0, 1))
            device = round(closure * 255)
            grip_due = abs(device - self.policy_grip) >= 3
            if isinstance(self.timed, servo_rtc.CbrRTC):
                grip_due = self.timed.grip_due(closure, dispatch)
            if grip_due:
                driver.send_gripper(closure)
                self.policy_grip = device
            return dispatch, observation

        def tick_policy(self):
            now = time.monotonic()
            if self.policy_stop:
                self._end_policy()
                return
            if self.recap is not None:
                try:
                    self.recap.confirm()
                    if self.recap.mode != "model":
                        if now - self.policy_heartbeat > args.stale_after:
                            raise RuntimeError("manual heartbeat lost")
                        if self.recap.mode == "human":
                            if now - self.recap.last_hand_time > args.stale_after:
                                raise RuntimeError("manual input expired")
                            if self.policy_executed >= self.policy_max_steps and self.recap.pending is None:
                                self.recap.emit("manual_limit")
                                self._end_policy()
                        return
                except Exception as exc:
                    self._reply_policy(self.policy_sequence, kind="error", error=str(exc))
                    self._end_policy()
                    return
            if self.policy_block is None:
                if now >= self.policy_idle_deadline:
                    self._end_policy()
                return
            try:
                if now - self.policy_heartbeat > args.stale_after:
                    raise RuntimeError("Policy command heartbeat lost")
                if now < self.policy_due:
                    return
                if self.timed is not None:
                    if now - self.policy_due > 1 / self.timed.hz:
                        raise RuntimeError(f"Policy backend missed a {self.timed.hz} Hz servo deadline")
                    self._tick_timed(now)
                    return
                if now - self.policy_due > policy_period:
                    raise RuntimeError("Policy backend missed a servo deadline")
                if self.policy_index == len(self.policy_block) or (self.policy_adaptive and self.policy_next is not None):
                    self._reply_policy(self.policy_sequence, kind="complete", steps=self.policy_index)
                    if self.policy_final:
                        self.get_logger().info(
                            f"Policy execution finished final block ({len(self.policy_block)} steps); stopping cleanly."
                        )
                        self._end_policy()
                        return
                    if self.policy_next is None:
                        raise RuntimeError("Next policy prediction was not ready at the handoff")
                    self._activate_policy_plan(self.policy_next, now, handoff=True)
                    self.policy_next = None
                if now - self.policy_capture >= 50 * policy_period:
                    raise RuntimeError("Policy action horizon expired")
                stamp, actual = self._policy_feedback()
                if stamp <= self.policy_previous_stamp:
                    raise RuntimeError("Stale UR feedback")
                self.policy_previous_stamp = stamp
                if self.policy_adaptive:
                    prefetch_due = (
                        self.policy_prefetch is None
                        and self.policy_index >= max(0, self.policy_target_steps - self.policy_lead)
                    )
                else:
                    prefetch_due = len(self.policy_block) - self.policy_index == self.policy_lead
                if not self.policy_final and prefetch_due:
                    capture = time.monotonic()
                    grip = driver.read_gripper_actual_position()["open_positive"]
                    # The first prefix point is the next command on the active plan's timeline.
                    delay = min(self.policy_lead, len(self.policy_block) - self.policy_index)
                    self.policy_prefetch = (capture, delay, self.policy_index)
                    start = self.policy_offset + self.policy_index
                    overlap = delay if self.policy_adaptive else max(delay, len(self.policy_horizon) - len(self.policy_block))
                    previous = self.policy_horizon[start:start + overlap]
                    self._reply_policy(
                        self.policy_sequence, kind="prefetch", state=[*actual, grip], capture=capture,
                        previous_actions=previous.tolist(), inference_delay=delay,
                    )
                action = self.policy_block[self.policy_index]
                dispatch, observation = self._dispatch_waypoint(action, actual, policy_period, True)
                if self.policy_start_event is not None:
                    self._reply_policy(
                        self.policy_sequence, kind="started", offset=self.policy_offset, steps=self.policy_target_steps,
                        capture_to_dispatch_ms=(dispatch - self.policy_capture) * 1000, **self.policy_start_event,
                    )
                    self.policy_start_event = None
                if self.recap is not None:
                    self.recap.dispatched(observation, dispatch, self.policy_sequence,
                                          self.policy_offset + self.policy_index, stamp)
                self.policy_index += 1
                self.policy_executed += 1
                self.policy_due = dispatch + policy_period
            except Exception as exc:
                self.get_logger().error(f"Policy execution stopped: {exc}")
                self._reply_policy(self.policy_sequence, kind="error", error=str(exc))
                self._end_policy()

        def _on_pose(self, msg) -> None:
            if self.teleop_source != "avp":
                return
            position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
            orientation = np.array(
                [
                    msg.pose.orientation.w,
                    msg.pose.orientation.x,
                    msg.pose.orientation.y,
                    msg.pose.orientation.z,
                ],
                dtype=float,
            )
            position_norm = np.linalg.norm(position)
            if position_norm > args.max_position_delta:
                self.get_logger().warn(f"Ignoring target outside max position delta: {position_norm:.3f} m")
                return
            angular_delta = quat_angle_rad_wxyz(orientation)
            if angular_delta > args.max_angular_delta:
                self.get_logger().warn(f"Ignoring target outside max angular delta: {angular_delta:.3f} rad")
                return
            gated = self.teleop_gate.apply(position, orientation)
            if gated is None:
                return
            position, orientation = gated
            if np.linalg.norm(position) > args.max_position_delta:
                self.get_logger().warn("Ignoring target outside position limit")
                return
            if quat_angle_rad_wxyz(orientation) > args.max_angular_delta:
                self.get_logger().warn("Ignoring target outside angular limit")
                return
            with lock:
                target.position = position
                target.orientation_wxyz = orientation
                target.pose_time = time.monotonic()
                target.pose_seq += 1

        def _on_gripper(self, msg) -> None:
            if self.teleop_source != "avp" or not self.teleop_gate.armed:
                return
            gripper_position = float(np.clip(msg.data, 0.0, 1.0))
            with lock:
                target.gripper_position = gripper_position
                target.gripper_time = time.monotonic()

        def disarm_for_initialization(self) -> None:
            if self.recording_gate is not None:
                self.recording_gate.close()
                self.recording_gate = None
            self.teleop_gate.disarm()
            self.gello_delta = None
            self.gello_pending_delta = False
            self.gello_settling = False
            self.gello_sample_seq = -1
            self.gello_last_motion_sample = 0.0
            with lock:
                target.position = None
                target.orientation_wxyz = None
                target.pose_time = 0.0
                target.gripper_position = None
                target.gripper_time = 0.0

        def arm_after_initialization(self) -> None:
            self.teleop_gate.arm()
            self.capture_init_state = "ready"
            with lock:
                target.position = None
                target.orientation_wxyz = None
                target.pose_time = 0.0
                target.gripper_position = None
                target.gripper_time = 0.0

        def fail_capture_initialization(self, error: str) -> None:
            self.disarm_for_initialization()
            self.get_logger().error(str(error))
            self.capture_init_state = "failed"
            self.capture_init_error = str(error)

        def publish_training_telemetry(self, payload: dict) -> None:
            if self.training_telemetry_publisher is None:
                return
            message = String()
            message.data = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            self.training_telemetry_publisher.publish(message)

    servo = RtdeServoConfig(
        speed=args.speed,
        acceleration=args.acceleration,
        dt=args.dt,
        lookahead_time=args.lookahead_time,
        gain=args.gain,
    )
    gripper = RobotiqGripperConfig(
        enabled=args.enable_gripper,
        host=args.gripper_host,
        port=args.gripper_port,
        speed=args.gripper_speed,
        force=args.gripper_force,
        activate_on_connect=not args.no_gripper_activate,
    )
    driver = GelloDriver(
        args.robot_ip,
        servo,
        gripper=gripper,
        gello_joint_speed_deg_s=[float(os.environ.get(f"GELLO_J{i}_MAX_DEG_S", "2")) for i in range(1, 7)],
        gello_joint_max_interval_s=[
            float(os.environ.get(f"GELLO_J{i}_MAX_INTERVAL_S", "0.10")) for i in range(1, 7)
        ],
        gello_joint_max_lead_deg=[
            float(os.environ.get(f"GELLO_J{i}_MAX_LEAD_DEG", "1")) for i in range(1, 7)
        ],
        gello_joint_carry_deg=gello_carry_deg,
        gello_speed_limit_enabled=os.environ.get("GELLO_DISABLE_SOFTWARE_SPEED_LIMIT") != "1",
        check_safety_limits=not args.skip_robot_safety_check,
        max_tcp_x_m=args.max_tcp_x,
        max_downward_delta_m=(args.max_downward_delta if args.max_downward_delta > 0 else None),
    )
    node = None
    rclpy_started = False
    servo_stopped = True
    last_gripper_position: Optional[float] = None
    last_gripper_send_time = 0.0
    last_protective_warning_time = 0.0
    last_gello_limit_report_time = None
    last_pose_seq = 0
    control_tick_id = 0
    action_feedback = AppliedActionFeedbackTracker()
    last_action_application_event = None
    last_applied_target_pose: Optional[np.ndarray] = None
    last_applied_gripper_open_positive: Optional[float] = None
    last_controller_observation_monotonic_ns = 0
    last_gripper_status = None
    last_command_accepted = False
    last_command_status = "no_command_yet"
    last_send_started_monotonic_ns = 0
    last_send_completed_monotonic_ns = 0
    last_requested_delta_position = np.zeros(3, dtype=float)
    last_requested_delta_orientation = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
    last_limited_delta_position = np.zeros(3, dtype=float)
    last_limited_delta_orientation = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
    last_limit_reasons: list[str] = []
    telemetry_period_sec = 1.0 / args.training_telemetry_rate
    next_telemetry_monotonic = time.monotonic()
    last_telemetry_warning_time = 0.0

    def limit_increment(
        position: np.ndarray, orientation: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        limited_position = position.copy()
        limited_orientation = orientation.copy()
        reasons: list[str] = []

        linear_limit = float("inf")
        if args.max_target_step > 0:
            linear_limit = min(linear_limit, args.max_target_step)
        if args.max_target_speed > 0:
            linear_limit = min(linear_limit, args.max_target_speed * args.dt)
        if np.isfinite(linear_limit):
            position_step = float(np.linalg.norm(limited_position))
            if position_step > linear_limit and position_step > 1e-9:
                limited_position = limited_position * (linear_limit / position_step)
                reasons.append(f"position step {position_step:.4f} m limited to {linear_limit:.4f} m")

        angular_limit = float("inf")
        if args.max_angular_step > 0:
            angular_limit = min(angular_limit, args.max_angular_step)
        if args.max_angular_speed > 0:
            angular_limit = min(angular_limit, args.max_angular_speed * args.dt)
        if np.isfinite(angular_limit):
            angular_step = quat_angle_rad_wxyz(limited_orientation)
            if angular_step > angular_limit and angular_step > 1e-9:
                limited_rotvec = quat_wxyz_to_rotvec(limited_orientation) * (angular_limit / angular_step)
                limited_orientation = rotvec_to_quat_wxyz(limited_rotvec)
                reasons.append(f"angular step {angular_step:.3f} rad limited to {angular_limit:.3f} rad")

        return limited_position, limited_orientation, reasons

    try:
        driver.connect()
        driver.enable()
        if args.enable_gripper:
            initial_applied = driver.read_applied_action()
            last_controller_observation_monotonic_ns = time.monotonic_ns()
            last_applied_target_pose = np.asarray(
                initial_applied["target_tcp_pose_rotvec"], dtype=float
            ).copy()
            last_applied_gripper_open_positive = float(initial_applied["gripper_action_open_positive"])
            last_gripper_status = initial_applied["gripper_status"]
        else:
            # Pose-only teleoperation remains supported, but telemetry is
            # explicitly marked unsuitable for the 7D training contract.
            last_applied_target_pose = driver.commanded_tcp_pose()
            last_applied_gripper_open_positive = 1.0
            last_controller_observation_monotonic_ns = time.monotonic_ns()

        rclpy.init()
        rclpy_started = True
        node = UR10eTeleopNode()
        downward_guard = driver.downward_guard_status()
        if downward_guard["enabled"]:
            node.get_logger().warn(
                "Downward TCP guard armed from startup pose: "
                f"reference_z={downward_guard['reference_tcp_z_m']:.4f} m, "
                f"max_descent={downward_guard['max_downward_delta_m']:.4f} m, "
                f"minimum_z={downward_guard['minimum_allowed_tcp_z_m']:.4f} m. "
                "A successful capture initialization will refresh the reference."
            )
        if args.enable_gripper:
            node.get_logger().info(f"UR10e RTDE backend subscribed to {args.topic} and {args.gripper_topic}")
        else:
            node.get_logger().info(f"UR10e RTDE backend subscribed to {args.topic}")
        if args.capture_init_service:
            node.get_logger().info(
                f"CBR 30 Hz / 15 steps or {servo_rtc.CONTROL_HZ} Hz: gain={servo_rtc.SERVO_GAIN:g}, "
                f"blend_ticks={len(servo_rtc.BLEND_WEIGHTS)}"
            )
            node.get_logger().info(f"Capture initialization service ready: {args.capture_init_service}")

        if not driver.gello_speed_limit_enabled:
            node.get_logger().warn("GELLO 六轴软件限速已关闭，仅用于联调")

        if gello_carry_disabled:
            node.get_logger().info("GELLO 六轴补角已关闭")
        elif settle_gello_j6:
            node.get_logger().info("GELLO J6 短时补角已启用：最多 2°，窗口 250 ms")

        while rclpy.ok():
            control_tick_id += 1

            # A sent command enters action history only after the next RTDE
            # observation reports the target pose and gripper request actually
            # held by the controller/URCap.  Until then no new action is sent.
            if not action_feedback.ready_for_command:
                try:
                    applied = driver.read_applied_action(
                        fallback_gripper_open_positive=(
                            float(action_feedback.pending.action[-1])
                            if action_feedback.pending is not None
                            else None
                        )
                    )
                    observed_monotonic_ns = time.monotonic_ns()
                    last_action_application_event = action_feedback.consume_applied(
                        applied["action"],
                        applied_control_tick_id=control_tick_id,
                        observed_monotonic_ns=observed_monotonic_ns,
                    )
                    last_controller_observation_monotonic_ns = observed_monotonic_ns
                    last_applied_target_pose = np.asarray(
                        applied["target_tcp_pose_rotvec"], dtype=float
                    ).copy()
                    last_applied_gripper_open_positive = float(applied["gripper_action_open_positive"])
                    last_gripper_status = applied["gripper_status"]
                    if last_action_application_event["command_confirmed"]:
                        last_command_status = "applied_by_next_rtde_observation"
                    else:
                        last_command_accepted = False
                        last_command_status = "controller_application_mismatch"
                except Exception as exc:
                    action_feedback.record_missing_feedback()
                    last_command_status = f"application_feedback_missing:{type(exc).__name__}"
                    if node is not None and time.monotonic() - last_telemetry_warning_time >= 1.0:
                        node.get_logger().warn(f"Action application feedback unavailable: {exc}")
                        last_telemetry_warning_time = time.monotonic()

            timeout = 0.002 if node.policy_session is not None else args.dt
            if node.timed is not None:
                timeout = max(0.0, min(timeout, node.policy_due - time.monotonic()))
            rclpy.spin_once(node, timeout_sec=timeout)
            if node.policy_session is not None:
                node.tick_policy()
                continue
            if node.take_capture_init_request():
                last_gello_limit_report_time = None
                node.get_logger().warn(
                    "Collection console requested initialization: stopping "
                    "teleoperation, opening the gripper, and returning to the "
                    "capture start pose."
                )
                node.disarm_for_initialization()
                action_feedback = AppliedActionFeedbackTracker()
                last_action_application_event = None
                last_command_accepted = False
                last_command_status = "capture_initialization_in_progress"
                servo_stopped = True
                try:
                    result = driver.initialize_capture_pose(
                        np.asarray(args.initial_joints, dtype=float),
                        speed=args.initial_joint_speed,
                        acceleration=args.initial_joint_acceleration,
                        max_joint_delta=args.initial_max_joint_delta,
                        joint_tolerance=args.initial_joint_tolerance,
                        gripper_open_max_pos=args.initial_gripper_open_max_pos,
                    )
                    applied = driver.read_applied_action()
                    last_controller_observation_monotonic_ns = time.monotonic_ns()
                    last_applied_target_pose = np.asarray(
                        applied["target_tcp_pose_rotvec"], dtype=float
                    ).copy()
                    last_applied_gripper_open_positive = float(applied["gripper_action_open_positive"])
                    last_gripper_status = applied["gripper_status"]
                    last_gripper_position = 0.0
                    last_gripper_send_time = time.monotonic()
                    last_requested_delta_position = np.zeros(3, dtype=float)
                    last_requested_delta_orientation = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
                    last_limited_delta_position = np.zeros(3, dtype=float)
                    last_limited_delta_orientation = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
                    last_limit_reasons = []
                    with lock:
                        last_pose_seq = target.pose_seq
                    if node.teleop_source == "gello":
                        signs = np.array([int(os.environ.get(f"GELLO_J{i}_SIGN", 0)) for i in range(1, 7)])
                        if not np.isin(signs, [-1, 1]).all():
                            raise ValueError("请配置已验证的 GELLO_J1_SIGN 到 GELLO_J6_SIGN")
                        driver.prepare_gello(result["actual_q_after"])
                        if node.recording_requested:
                            node.recording_gate = RecordingGate()
                        node.gello_signs = signs
                        node.gello_since = time.monotonic()
                        node.capture_init_state = "waiting_for_leader"
                    else:
                        node.arm_after_initialization()
                    last_command_status = "capture_initialization_complete"
                    node.get_logger().info(
                        "Capture home pose verified: "
                        f"max_joint_error={result['max_joint_error_after_rad']:.6f} rad, "
                        f"gripper_POS={result['gripper_position_device']}, "
                        f"downward_reference_z="
                        f"{result['downward_guard']['reference_tcp_z_m']:.4f} m, "
                        f"minimum_z="
                        f"{result['downward_guard']['minimum_allowed_tcp_z_m']:.4f} m."
                    )
                except Exception as exc:
                    last_command_status = f"capture_initialization_failed:{type(exc).__name__}"
                    node.fail_capture_initialization(str(exc))
                    node.get_logger().error(
                        f"Capture initialization failed; teleoperation remains disarmed: {exc}"
                    )
                continue
            gello = node.teleop_source == "gello"
            if (
                gello
                and node.capture_init_state == "ready"
                and time.monotonic() - target.pose_time > args.stale_after
            ):
                driver.stop_gello()
                servo_stopped = True
                last_command_accepted = False
                last_command_status = "gello_input_lost"
                node.fail_capture_initialization("GELLO 输入超时，请检查串口、松开扳机并按 q")
            if (
                gello
                and node.gello_pending_delta
                and time.monotonic() - node.gello_last_motion_sample > args.stale_after
            ):
                driver.stop_gello()
                servo_stopped = True
                last_command_accepted = False
                last_command_status = "gello_delta_expired"
                node.fail_capture_initialization("GELLO 增量逾时，跟随已停止，请重新初始化")
            if node.recording_gate is not None and node.recording_gate.poll(
                ready=(
                    node.capture_init_state == "ready"
                    and node.gello_trigger_open
                    and time.monotonic() - target.pose_time <= args.stale_after
                )
            ):
                driver.stop_gello()
                servo_stopped = True
                node.gello_delta = None
                node.gello_pending_delta = False
                node.gello_settling = False
                target.gripper_position = None
                last_pose_seq = target.pose_seq
            with lock:
                position = None if target.position is None else target.position.copy()
                orientation = None if target.orientation_wxyz is None else target.orientation_wxyz.copy()
                pose_time = target.pose_time
                pose_seq = target.pose_seq
                gripper_position = target.gripper_position
            now = time.monotonic()
            has_new_pose = pose_seq != last_pose_seq
            gripper_send_due = False
            if args.enable_gripper and gripper_position is not None:
                gripper_send_due = last_gripper_position is None
                if last_gripper_position is not None:
                    gripper_send_due = abs(gripper_position - last_gripper_position) >= (
                        0.03 if gello else args.gripper_deadband
                    ) or (gello and gripper_position == 0.0 and last_gripper_position > 0.0)
                gripper_send_due = (
                    gripper_send_due and now - last_gripper_send_time >= args.gripper_min_interval
                )
            pose_send_due = bool(
                has_new_pose
                and (
                    (gello and node.gello_pending_delta) or (position is not None and orientation is not None)
                )
                and now - pose_time <= args.stale_after
            )
            can_send = action_feedback.ready_for_command
            if can_send and (pose_send_due or gripper_send_due):
                command_accepted = True
                reasons: list[str] = []
                if pose_send_due:
                    last_pose_seq = pose_seq
                    last_send_started_monotonic_ns = time.monotonic_ns()
                    if gello:
                        try:
                            limited_position, limited_orientation = driver.send_gello_delta(
                                node.gello_delta, node.gello_period, settling=node.gello_settling
                            )
                            node.gello_pending_delta = False
                        except RuntimeError as exc:
                            driver.stop_gello()
                            servo_stopped = True
                            last_command_accepted = False
                            last_command_status = "gello_command_rejected"
                            node.fail_capture_initialization(str(exc))
                            continue
                        # GELLO requests joint increments. Only the limited TCP increment
                        # has a Cartesian representation in this input mode.
                        last_requested_delta_position = None
                        last_requested_delta_orientation = None
                    else:
                        assert position is not None and orientation is not None
                        limited_position, limited_orientation, reasons = limit_increment(
                            position, orientation
                        )
                        last_requested_delta_position = position.copy()
                        last_requested_delta_orientation = orientation.copy()
                        command_accepted = driver.send_relative_pose(limited_position, limited_orientation)
                    last_limited_delta_position = limited_position.copy()
                    last_limited_delta_orientation = limited_orientation.copy()
                    reasons.extend(driver.last_target_limit_reasons)
                    last_limit_reasons = list(reasons)
                    last_send_completed_monotonic_ns = time.monotonic_ns()
                else:
                    last_send_started_monotonic_ns = time.monotonic_ns()
                    last_send_completed_monotonic_ns = last_send_started_monotonic_ns

                last_command_accepted = bool(command_accepted)
                if command_accepted:
                    if gripper_send_due:
                        assert gripper_position is not None
                        driver.send_gripper(gripper_position, gello=gello)
                        last_gripper_position = gripper_position
                        last_gripper_send_time = now
                        last_send_completed_monotonic_ns = time.monotonic_ns()
                    commanded_pose = driver.commanded_tcp_pose()
                    commanded_gripper_closed = (
                        float(last_gripper_position)
                        if last_gripper_position is not None
                        else (
                            (1.0 - float(last_applied_gripper_open_positive)) / 2.0
                            if last_applied_gripper_open_positive is not None
                            else 0.0
                        )
                    )
                    expected_action = np.concatenate(
                        [
                            commanded_pose,
                            np.asarray(
                                [1.0 - 2.0 * commanded_gripper_closed],
                                dtype=float,
                            ),
                        ]
                    )
                    action_feedback.register_sent(
                        expected_action,
                        control_tick_id=control_tick_id,
                        sent_monotonic_ns=last_send_completed_monotonic_ns,
                    )
                    last_command_status = "sent_pending_controller_observation"
                    servo_stopped = False
                    if reasons and gello:
                        if last_gello_limit_report_time is None or now - last_gello_limit_report_time >= 5.0:
                            node.get_logger().info(f"GELLO command limited: {'; '.join(reasons)}")
                            last_gello_limit_report_time = now
                    elif reasons and node is not None and now - last_protective_warning_time >= 0.5:
                        node.get_logger().warn(f"Target limited: {'; '.join(reasons)}")
                        last_protective_warning_time = now
                else:
                    rejection_reason = driver.last_safety_rejection_reason
                    if rejection_reason:
                        last_limit_reasons = [*reasons, rejection_reason]
                    last_command_status = "rejected_by_safety_or_servo_return"
                    driver.stop_servo()
                    servo_stopped = True
                    if node is not None and now - last_protective_warning_time >= 0.5:
                        node.get_logger().warn(
                            "Protective stop: "
                            f"{rejection_reason or 'robot safety check or servo rejected target'}"
                        )
                        last_protective_warning_time = now
            elif (
                can_send and position is not None and now - pose_time > args.stale_after and not servo_stopped
            ):
                last_command_accepted = False
                last_command_status = "stale_source_servo_stopped"
                driver.stop_servo()
                servo_stopped = True

            if args.training_telemetry_topic and now >= next_telemetry_monotonic:
                # Advance from the prior deadline so a slow iteration does not
                # permanently phase-shift the declared telemetry cadence.
                while next_telemetry_monotonic <= now:
                    next_telemetry_monotonic += telemetry_period_sec
                try:
                    actual_state = driver.read_actual_state(
                        include_extended=not args.training_telemetry_basic
                    )
                    actual_read_monotonic_ns = time.monotonic_ns()
                    gripper_state_read_monotonic_ns = 0
                    gripper_actual_for_sample = None
                    if args.enable_gripper:
                        gripper_actual = driver.read_gripper_actual_position()
                        gripper_state_read_monotonic_ns = time.monotonic_ns()
                        gripper_actual_for_sample = float(gripper_actual["open_positive"])
                        last_gripper_status = dict(last_gripper_status or {})
                        last_gripper_status["POS"] = int(gripper_actual["position_device"])
                    executed_target = (
                        driver.commanded_tcp_pose()
                        if last_applied_target_pose is None
                        else last_applied_target_pose.copy()
                    )
                    controller_observed_action = None
                    if (
                        last_applied_target_pose is not None
                        and last_applied_gripper_open_positive is not None
                    ):
                        controller_observed_action = {
                            "action_id": (
                                -1
                                if last_action_application_event is None
                                else int(last_action_application_event["action_id"])
                            ),
                            "action": np.concatenate(
                                [
                                    executed_target,
                                    np.asarray(
                                        [last_applied_gripper_open_positive],
                                        dtype=float,
                                    ),
                                ]
                            ).tolist(),
                            "observed_monotonic_ns": int(last_controller_observation_monotonic_ns),
                            "observation_source": ("controller_target_tcp_and_robotiq_pre"),
                        }
                    actual_tcp = actual_state.pop("actual_tcp_pose_rotvec")
                    payload = {
                        "schema_version": "teleop_training_telemetry_v2",
                        "publish_wall_time_ns": time.time_ns(),
                        "publish_monotonic_ns": time.monotonic_ns(),
                        "actual_state_read_monotonic_ns": actual_read_monotonic_ns,
                        "gripper_state_read_monotonic_ns": (gripper_state_read_monotonic_ns or None),
                        "control_tick_id": control_tick_id,
                        "executed_action_seq": action_feedback.executed_action_seq,
                        "source_pose_seq": pose_seq,
                        "source_pose_monotonic_ns": int(pose_time * 1_000_000_000),
                        "command_accepted": last_command_accepted,
                        "command_status": last_command_status,
                        "teleop_armed": node.teleop_gate.armed,
                        "teleop_source": node.teleop_source,
                        "gello_recording_gate": node.recording_gate.name if node.recording_gate else None,
                        "gello_input_ready": node.gello_trigger_open
                        and now - node.gello_last_sample <= args.stale_after,
                        "requested_gello_delta_rad": None
                        if node.gello_delta is None
                        else node.gello_delta.tolist(),
                        "requested_gello_joints_rad": driver.gello_commanded_joints if gello else None,
                        "gello_settling": node.gello_settling if gello else False,
                        "gello_carry_disabled": gello_carry_disabled if gello else None,
                        "gello_joint_gains": gello_joint_gains.tolist() if gello else None,
                        "gello_speed_limit_enabled": driver.gello_speed_limit_enabled if gello else None,
                        "gello_joint_speed_deg_s": np.rad2deg(driver.gello_joint_speed_rad_s).tolist()
                        if gello
                        else None,
                        "capture_init_seq": node.capture_init_seq,
                        "capture_init_state": node.capture_init_state,
                        "capture_init_error": node.capture_init_error,
                        "downward_guard": driver.downward_guard_status(),
                        "command_ack_semantics": ("next_rtde_target_tcp_and_robotiq_pre_observation"),
                        "action_feedback_supported": bool(args.enable_gripper),
                        "action_feedback": action_feedback.summary(),
                        "control.applied_action": last_action_application_event,
                        "control.observed_action": controller_observed_action,
                        "send_started_monotonic_ns": last_send_started_monotonic_ns,
                        "send_completed_monotonic_ns": last_send_completed_monotonic_ns,
                        "requested_delta_position_m": None
                        if last_requested_delta_position is None
                        else last_requested_delta_position.tolist(),
                        "requested_delta_orientation_wxyz": None
                        if last_requested_delta_orientation is None
                        else last_requested_delta_orientation.tolist(),
                        "limited_delta_position_m": last_limited_delta_position.tolist(),
                        "limited_delta_orientation_wxyz": last_limited_delta_orientation.tolist(),
                        "limit_reasons": list(last_limit_reasons),
                        "actual_tcp_pose_rotvec": actual_tcp.tolist(),
                        "actual_tcp_pose_quat_wxyz": [
                            *actual_tcp[:3].tolist(),
                            *rotvec_to_quat_wxyz(actual_tcp[3:]).tolist(),
                        ],
                        "executed_target_pose_rotvec": executed_target.tolist(),
                        "executed_target_pose_quat_wxyz": [
                            *executed_target[:3].tolist(),
                            *rotvec_to_quat_wxyz(executed_target[3:]).tolist(),
                        ],
                        "gripper_command_closed_fraction": (
                            None
                            if last_applied_gripper_open_positive is None
                            else float((1.0 - last_applied_gripper_open_positive) / 2.0)
                        ),
                        "gripper_action_open_positive": (last_applied_gripper_open_positive),
                        "gripper_actual_open_positive": (gripper_actual_for_sample),
                        "gripper_status": last_gripper_status,
                        "servo_stopped": servo_stopped,
                        "extended_state": {key: value.tolist() for key, value in actual_state.items()},
                    }
                    node.publish_training_telemetry(payload)
                except Exception as exc:
                    if now - last_telemetry_warning_time >= 1.0:
                        node.get_logger().warn(f"Training telemetry read failed: {exc}")
                        last_telemetry_warning_time = now
    except KeyboardInterrupt:
        if node is not None:
            node.get_logger().info("Stopping UR10e RTDE backend.")
    finally:
        driver.emergency_stop()
        driver.disconnect()
        if node is not None:
            if node.recording_gate is not None:
                node.recording_gate.close()
            node.destroy_node()
        if rclpy_started and rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
