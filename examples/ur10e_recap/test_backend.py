"""Run the actual ROS node callbacks against in-memory transports. No RTDE, ROS or serial connection."""

# ruff: noqa: SLF001  # Exercise ROS callbacks via a mocked transport.
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np


@dataclass
class Servo:
    dt: float
    gain: float = 1000.0


class Node:
    def __init__(self, _name):
        self.create_publisher = MagicMock()
        self.create_subscription = MagicMock()
        self.create_service = MagicMock()
        self.get_logger = MagicMock()
        self.destroy_node = MagicMock()


class BackendTest(unittest.TestCase):
    def test_end_to_end(self):
        deps = {
            k: MagicMock()
            for k in (
                "teleop_ur10e_rtde.driver",
                "teleop_ur10e_rtde.ros2_node",
                "teleop_ur10e_rtde.math_utils",
                "teleop_ur10e_rtde.execution_feedback",
                "ur_capture.driver",
            )
        }
        deps["rclpy.node"] = SimpleNamespace(Node=Node)
        path = Path(__file__).resolve().parents[1] / "ur10e_capture/ur_capture/ros2_node.py"
        spec = importlib.util.spec_from_file_location("offline_ur_test", path)
        module = importlib.util.module_from_spec(spec)
        ros = MagicMock()
        ros.spin_once.side_effect = self.exercise
        driver = MagicMock()
        self.driver = driver
        driver.servo = Servo(0.002)
        driver.downward_guard_status.return_value = {"enabled": False}
        driver.commanded_tcp_pose.return_value = np.zeros(6)
        driver.read_applied_action.return_value = {
            "target_tcp_pose_rotvec": [0.0] * 6,
            "gripper_action_open_positive": 1.0,
            "gripper_status": {"PRE": 0, "STA": 3, "FLT": 0},
        }
        driver.read_gripper_actual_position.return_value = {"open_positive": 1.0}
        receiver = driver._rtde_receive
        receiver.getActualTCPPose.return_value = [0.0] * 6
        receiver.getSafetyMode.return_value = 1
        receiver.getTimestamp.side_effect = time.monotonic
        args = SimpleNamespace(
            speed=0.02,
            max_speed=0.05,
            acceleration=0.1,
            max_acceleration=0.5,
            dt=0.002,
            max_position_delta=0.05,
            max_angular_delta=0.25,
            max_downward_delta=0.32,
            stale_after=0.25,
            training_telemetry_rate=30,
            capture_init_service="init",
            initial_joints=[0] * 6,
            initial_joint_speed=0.1,
            initial_joint_acceleration=0.2,
            initial_max_joint_delta=1.0,
            initial_joint_tolerance=0.015,
            initial_gripper_open_max_pos=15,
            lookahead_time=0.1,
            gain=300,
            enable_gripper=True,
            gripper_host="unused",
            gripper_port=0,
            gripper_speed=0.5,
            gripper_force=0.5,
            no_gripper_activate=True,
            robot_ip="unused",
            skip_robot_safety_check=False,
            max_tcp_x=-0.5,
            topic="test",
            gripper_topic="grip",
            training_telemetry_topic="telemetry",
            gripper_min_interval=0.1,
            max_target_step=0.03,
            max_target_speed=0.0,
            max_angular_step=0.08,
            max_angular_speed=0.0,
        )
        with patch.dict(sys.modules, deps), patch.dict(os.environ, {f"GELLO_J{i}_SIGN": "1" for i in range(1, 7)}):
            spec.loader.exec_module(module)
            module.parse_args = lambda: args
            module._require_ros2 = lambda: (ros, None, None, None, SimpleNamespace, None)
            module.GelloDriver = lambda *a, **kw: driver
            module.main()
        assert self.finished

    def exercise(self, node, **kw):
        node.capture_init_state = "waiting_for_leader"
        response = node._start_recap(None, SimpleNamespace(success=False))
        assert response.success
        session = json.loads(response.message)["session"]

        def send(kind, **data):
            node._on_policy_command(SimpleNamespace(data=json.dumps({"session": session, "kind": kind, **data})))

        def execute(seq):
            stamp = time.monotonic()
            send(
                "execute",
                seq=seq,
                capture=stamp,
                anchor=stamp,
                lead=2,
                steps=20,
                workspace=None,
                adaptive_handoff=True,
                max_steps=900,
                actions=[[0.0] * 6 + [1.0]] * 50,
            )

        execute(1)
        node.tick_policy()
        self.driver.send_relative_pose.assert_called_once()
        time.sleep(0.012)
        node.tick_policy()
        assert node.recap.count == 1
        node.policy_next = object()
        node.policy_prefetch = object()
        send("hold")
        assert node.policy_next is None
        assert node.policy_prefetch is None
        assert node.policy_block is None
        assert node.recap.mode == "hold"
        execute(2)
        assert node.policy_block is None
        send("manual", hand_seq=0, ticks=[100] * 6 + [2305], sample_ns=time.monotonic_ns(), confirmed=True)
        time.sleep(0.012)
        node.tick_policy()
        assert node.recap.mode == "human"
        assert node.recap.count == 2
        self.driver.send_gello_delta.assert_not_called()
        time.sleep(0.023)
        send("manual", hand_seq=1, ticks=[103] * 6 + [2305], sample_ns=time.monotonic_ns())
        self.driver.send_gello_delta.assert_called_once()
        node.policy_heartbeat = time.monotonic() - 1
        node.tick_policy()
        assert node.policy_session is None
        self.driver.send_relative_pose.assert_called_once()
        events = [json.loads(c.args[0].data) for c in node.policy_ack.publish.call_args_list]
        assert [e["source"] for e in events if e["kind"] == "trace"] == ["model", "human"]
        assert events[-1]["kind"] == "closed"
        assert events[-2]["kind"] == "error"
        assert "heartbeat" in events[-2]["error"]
        self.finished = True
        raise KeyboardInterrupt


if __name__ == "__main__":
    unittest.main()
