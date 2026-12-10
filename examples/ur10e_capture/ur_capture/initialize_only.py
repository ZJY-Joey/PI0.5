"""Request the same GELLO homing operation as collect.sh without starting collection."""

from __future__ import annotations

import argparse
import json
import math
import os
import time


def initialize(node, ros, message_type, trigger_type, args):
    latest = None

    def on_telemetry(message):
        nonlocal latest
        state = json.loads(message.data)
        if isinstance(state, dict):
            latest = state

    subscription = node.create_subscription(message_type, args.telemetry_topic, on_telemetry, 100)
    client = node.create_client(trigger_type, args.service)
    try:
        if not client.wait_for_service(timeout_sec=args.service_wait_sec):
            raise RuntimeError(
                f"找不到初始化服务 {args.service!r}。请在采集目录启动 ./start_ur10e_backend.sh。"
            )
        print("此操作会打开夹爪并回到采集起点。请确认夹爪为空、回位路径无障碍。", flush=True)
        try:
            confirmed = input("按 Enter 开始回位，按 Ctrl+C 取消：") == ""
        except (EOFError, KeyboardInterrupt):
            confirmed = False
        if not confirmed:
            print("已取消初始化。", flush=True)
            return 1

        future = client.call_async(trigger_type.Request())
        ros.spin_until_future_complete(node, future, timeout_sec=args.service_wait_sec)
        if not future.done():
            raise RuntimeError("后端未返回初始化序号。请查看后端状态后再操作。")
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"初始化请求被拒绝：{response.message if response else '无响应'}")
        if not response.message.isdecimal():
            raise RuntimeError("后端返回的初始化序号无效。请查看后端状态。")
        expected_seq = int(response.message)

        deadline = time.monotonic() + args.init_timeout_sec
        while ros.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ros.spin_once(node, timeout_sec=min(remaining, 0.2))
            if latest is None:
                continue
            sequence = latest.get("capture_init_seq")
            if not isinstance(sequence, int) or sequence < expected_seq:
                continue
            if sequence > expected_seq:
                raise RuntimeError("这次初始化已被后端的新请求替代。")
            if latest.get("teleop_source") != "gello":
                continue
            state = latest.get("capture_init_state")
            if state == "failed":
                raise RuntimeError(str(latest.get("capture_init_error") or "UR 回位失败"))
            if state in ("waiting_for_leader", "ready"):
                print("UR 已回到采集起点，夹爪已打开。", flush=True)
                print("training_capture_initialization_ready=true", flush=True)
                return 0
        raise RuntimeError("未收到后端的回位完成状态。请在后端终端核对。")
    finally:
        node.destroy_subscription(subscription)
        node.destroy_client(client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--service",
        default=os.environ.get("ROBOT_CAPTURE_INIT_SERVICE", "Initialize_Capture") + "_Gello_Record",
        help="ROS 2 service used for GELLO capture homing.",
    )
    parser.add_argument(
        "--telemetry-topic", default=os.environ.get("TRAINING_TELEMETRY_TOPIC", "Training_Telemetry")
    )
    parser.add_argument("--service-wait-sec", type=float, default=5.0)
    parser.add_argument("--init-timeout-sec", type=float, default=90.0)
    args = parser.parse_args()
    for timeout in (args.service_wait_sec, args.init_timeout_sec):
        if not math.isfinite(timeout) or timeout <= 0:
            parser.error("timeouts must be finite and positive")

    try:
        import rclpy
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
    except ImportError as exc:
        parser.exit(2, f"请先加载 ROS 2 环境：{exc}\n")

    rclpy.init()
    node = rclpy.create_node(f"ur10e_capture_init_{os.getpid()}")
    try:
        return initialize(node, rclpy, String, Trigger, args)
    except RuntimeError as exc:
        parser.exit(1, f"初始化未完成：{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "已退出等待。如果已经确认回位，请在后端终端核对运动状态。\n")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
