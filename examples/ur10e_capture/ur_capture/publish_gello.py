"""Publish USB leader input to the single UR backend, independently of recording."""

import argparse
import json
import math
import time

from ur_capture.gello_capture import (
    GELLO_DELTA_TOPIC,
    GELLO_QUEUE_DEPTH,
    RADIANS_PER_TICK,
    TRIGGER_RELEASED_TICKS,
    GelloDeltas,
    trigger_fraction,
)
from ur_capture.leader_serial import (
    DEFAULT_SERIAL_PORT,
    leader_port,
    read_all_positions,
)


class GelloPublisher:
    def __init__(self, node, telemetry_topic, joint=None):
        from std_msgs.msg import Int64MultiArray, String

        self.message_type = Int64MultiArray
        self.publisher = node.create_publisher(Int64MultiArray, GELLO_DELTA_TOPIC, GELLO_QUEUE_DEPTH)
        self.deltas = GelloDeltas()
        self.sample_seq = 0
        self.waiting_for_release = False
        self.joint = joint
        self.joint_input_ticks = 0
        self.joint_start = None
        self.joint_peak_deg_s = 0.0
        self.last_joint_report = 0.0
        self.epoch = -1
        self.reset_ready = False
        self.last_status = None
        node.create_subscription(String, telemetry_topic, self.on_telemetry, 1)

    def on_telemetry(self, message):
        state = json.loads(message.data)
        mode = state.get("teleop_source")
        phase = state.get("capture_init_state")
        seq = state.get("capture_init_seq")
        self.reset_ready = bool(state.get("gello_input_ready"))
        if mode == "gello" and phase == "waiting_for_leader":
            if self.epoch != seq:
                self.epoch = seq
                self.deltas = GelloDeltas()
                self.sample_seq = 0
                self.joint_input_ticks = 0
                self.waiting_for_release = True
        elif mode != "gello" or phase != "ready" or seq != self.epoch:
            # A restarted process must observe a fresh rebase before taking control.
            self.epoch = -1
        status = (mode, phase, seq)
        if status != self.last_status:
            print(
                f"UR 输入={mode} 初始化={phase} 序号={seq} {state.get('capture_init_error', '')}", flush=True
            )
            self.last_status = status
            self.joint_start = None
            self.joint_peak_deg_s = 0.0

        if self.joint is not None and mode == "gello" and phase == "ready":
            self.report_joint_following(state)

    def report_joint_following(self, state):
        feedback = state.get("extended_state") or {}
        angles, velocities = feedback.get("actual_q"), feedback.get("actual_qd")
        if not angles or not velocities:
            return
        i = self.joint - 1
        if self.joint_start is None:
            self.joint_start = angles[i]
            caps = state.get("gello_joint_speed_deg_s")
            gains = state.get("gello_joint_gains")
            if state.get("gello_speed_limit_enabled") is False:
                print(f"J{self.joint} 软件限速已关闭", flush=True)
            elif caps:
                print(f"J{self.joint} 软件速度上限 {caps[i]:g}°/s", flush=True)
            if gains:
                print(f"J{self.joint} 关节增量倍率 {gains[i]:g}×", flush=True)
        velocity = math.degrees(velocities[i])
        self.joint_peak_deg_s = max(self.joint_peak_deg_s, abs(velocity))
        now = time.monotonic()
        if now - self.last_joint_report >= 1:
            travel = math.degrees(angles[i] - self.joint_start)
            leader_travel = math.degrees(self.joint_input_ticks * RADIANS_PER_TICK)
            joints = state.get("requested_gello_joints_rad")
            setpoint = math.degrees(joints[i] - self.joint_start) if joints else 0.0
            print(
                f"J{self.joint} GELLO {leader_travel:+.2f}°，指令 {setpoint:+.2f}°，"
                f"UR 实测 {travel:+.2f}°，峰值 {self.joint_peak_deg_s:.2f}°/s",
                flush=True,
            )
            self.last_joint_report = now

    def publish(self, started, ticks):
        if self.epoch < 0 or (self.waiting_for_release and trigger_fraction(ticks[6])):
            # Disarmed frames only advertise serial/trigger readiness.
            if self.epoch < 0 and self.deltas.previous is None:
                self.deltas.update(ticks[:6])
            data = [-1, started, 0, *([0] * 6), ticks[6]]
        else:
            self.waiting_for_release = False
            joint_ticks = ticks[:6]
            if self.joint is not None:
                joint_ticks = [value if i == self.joint else 0 for i, value in enumerate(joint_ticks, 1)]
            delta = self.deltas.update(joint_ticks)
            if self.joint is not None:
                self.joint_input_ticks += int(delta[self.joint - 1])
            trigger = ticks[6] if self.joint is None else TRIGGER_RELEASED_TICKS
            data = [self.epoch, started, self.sample_seq, *delta.tolist(), trigger]
            self.sample_seq += 1
        msg = self.message_type()
        msg.data = data
        self.publisher.publish(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--telemetry-topic", default="Training_Telemetry")
    parser.add_argument("--init-service", default="Initialize_Capture")
    parser.add_argument(
        "--initialize", action="store_true", help="松开扳机后打开夹爪并让 UR 回到采集起点，可独立测试跟随"
    )
    parser.add_argument("--joint", type=int, choices=range(1, 7), help="只跟随指定关节并显示 UR 实测速度")
    args = parser.parse_args()
    import rclpy
    from std_srvs.srv import Trigger

    rclpy.init()
    node = rclpy.create_node("gello_leader")
    try:
        bridge = GelloPublisher(node, args.telemetry_topic, args.joint)
        client = node.create_client(Trigger, args.init_service + "_Gello") if args.initialize else None
        future = None
        error = ""
        with leader_port(args.serial_port) as fd:
            print(f"GELLO 已连接 {args.serial_port}。Ctrl+C 停止发送输入。", flush=True)
            if client is None:
                print("等待 UR 回位后取零。采集时可在 collect 终端按 q 回位。", flush=True)
            else:
                print("独立联调：扳机松开且输入就绪后将打开夹爪并回到采集起点。", flush=True)
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0)
                started = time.monotonic_ns()
                try:
                    ticks = read_all_positions(fd)
                except (OSError, RuntimeError) as exc:
                    if error != str(exc):
                        print(f"GELLO 串口读取失败：{exc}", flush=True)
                    error = str(exc)
                else:
                    error = ""
                    bridge.publish(started, ticks)
                    if client and future is None and bridge.reset_ready and client.service_is_ready():
                        future = client.call_async(Trigger.Request())
                if future is not None and future.done():
                    response = future.result()
                    if not response.success:
                        raise RuntimeError(response.message)
                    client = future = None
                remaining = 1 / 30 - (time.monotonic_ns() - started) * 1e-9
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"GELLO 停止：{exc}")
