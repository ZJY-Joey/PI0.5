from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

from teleoperation.cli.collect_training_session import (
    TelemetryMonitor,
    _print_menu,
    _read_menu_key,
    _run_episode,
    capture_initialization_ready,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Persistent keyboard console for a multi-episode collection session."
    )
    parser.add_argument("task", help="Task label shared by episodes in this session.")
    parser.add_argument("object_name", help="Object/category label shared by episodes.")
    parser.add_argument("--teleop", choices=("avp", "gello"), default="avp")
    parser.add_argument("--session", default="")
    parser.add_argument("--init-service", default="Initialize_Capture")
    parser.add_argument("--telemetry-topic", default="Training_Telemetry")
    parser.add_argument("--service-wait-sec", type=float, default=5.0)
    parser.add_argument("--init-timeout-sec", type=float, default=90.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.service_wait_sec <= 0 or args.init_timeout_sec <= 0:
        raise ValueError("timeouts must be positive")
    session = args.session.strip() or time.strftime("%Y%m%d_%H%M%S")
    repo_root = Path(os.environ["TELEOP_ROOT"])
    record_script = Path(__file__).resolve().parents[1] / "record_training_episode.sh"
    if not record_script.is_file():
        raise FileNotFoundError(record_script)

    try:
        import rclpy
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
    except ImportError as exc:
        raise RuntimeError("ROS2 Python packages are required; source ROS2 before collect") from exc

    rclpy.init()
    node = rclpy.create_node(f"teleoperation_collect_{os.getpid()}")
    monitor = TelemetryMonitor()
    node.create_subscription(String, args.telemetry_topic, monitor.update, 100)
    service = args.init_service + ("_Gello" if args.teleop == "gello" else "")
    init_client = node.create_client(Trigger, service)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    episode_count = 0
    prepared_epoch = None
    try:
        spin_thread.start()
        if not init_client.wait_for_service(timeout_sec=args.service_wait_sec):
            raise RuntimeError(f"找不到初始化服务 {service!r}；请启动或重启 scripts/start_ur10e_backend.sh")
        print(
            f"collect 已连接后端。teleop={args.teleop} task={args.task} object={args.object_name} session={session}"
        )
        while True:
            latest = monitor.snapshot()
            _print_menu(
                session=session,
                episode_count=episode_count,
                ready=(
                    capture_initialization_ready(latest)
                    and latest.get("capture_init_seq") == prepared_epoch
                    and latest.get("teleop_source", "avp") == args.teleop
                ),
            )
            key = _read_menu_key()
            print(key if key != " " else "Space", flush=True)
            if key == "x":
                break
            if key == "q":
                prepared_epoch = None
                latest = monitor.snapshot() or {}
                before_seq = int(latest.get("capture_init_seq", -1))
                existing_state = str(latest.get("capture_init_state", "unknown"))
                if existing_state == "moving" and latest.get("teleop_source", "avp") != args.teleop:
                    print("请等待当前初始化结束，再按 q 选择本次输入。", flush=True)
                    continue
                if existing_state == "moving":
                    print(
                        f"接管后端已有的初始化（state={existing_state}），不会重复移动机械臂。",
                        flush=True,
                    )
                    try:
                        initialized = monitor.wait_for_initialization(
                            after_seq=before_seq - 1,
                            timeout_sec=args.init_timeout_sec,
                        )
                    except (RuntimeError, TimeoutError) as exc:
                        print(f"初始化未完成：{exc}", flush=True)
                    else:
                        prepared_epoch = initialized["capture_init_seq"]
                        print("已有初始化已完成，可以按 r 录制。", flush=True)
                    continue
                if existing_state == "rebasing":
                    print(
                        "后端仍是旧版 rebasing 状态；退出 collect 并重启一次 "
                        "scripts/start_ur10e_backend.sh 后即可清除。",
                        flush=True,
                    )
                    continue
                print(
                    "即将打开夹爪并移动到固定采集起点；请确认路径无障碍、夹爪未持物。",
                    flush=True,
                )
                future = init_client.call_async(Trigger.Request())
                deadline = time.monotonic() + args.service_wait_sec
                while not future.done() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not future.done():
                    print("初始化服务没有响应。", flush=True)
                    continue
                response = future.result()
                if response is None or not response.success:
                    message = "no response" if response is None else response.message
                    print(f"初始化请求被拒绝：{message}", flush=True)
                    continue
                if response.message.isdecimal():
                    before_seq = int(response.message) - 1
                try:
                    initialized = monitor.wait_for_initialization(
                        after_seq=before_seq,
                        timeout_sec=args.init_timeout_sec,
                    )
                except (RuntimeError, TimeoutError) as exc:
                    print(f"初始化未完成：{exc}", flush=True)
                else:
                    prepared_epoch = initialized["capture_init_seq"]
                    print("初始化完成：机械臂位于固定起点，夹爪已打开。")
                continue
            if key == "r":
                latest = monitor.snapshot() or {}
                if (
                    prepared_epoch is None
                    or not capture_initialization_ready(latest)
                    or latest.get("capture_init_seq") != prepared_epoch
                    or latest.get("teleop_source", "avp") != args.teleop
                ):
                    print("拒绝录制：请先按 q 完成初始化。", flush=True)
                    continue
                environment = os.environ.copy()
                environment["COLLECTION_SESSION"] = session
                environment["COLLECT_MANAGED_RECORDING"] = "1"
                command = [
                    str(record_script),
                    args.task,
                    args.object_name,
                    "--expected-teleop-source",
                    args.teleop,
                    "--expected-capture-seq",
                    str(prepared_epoch),
                ]
                prepared_epoch = None
                print("episode 开始；操作完成后按空格停止。", flush=True)
                returncode = _run_episode(repo_root, command, environment)
                if returncode == 0:
                    episode_count += 1
                    print("episode 已保存。下一条请先按 q 复位，再按 r 录制。")
                else:
                    print(
                        f"episode 录制失败（exit={returncode}）；相机和 UR 后端保持运行，"
                        "遥操作输入由独立终端管理。",
                        flush=True,
                    )
                continue
            print("无效按键；请使用 q、r 或 x。", flush=True)
    except KeyboardInterrupt:
        print("\ncollect 已停止；相机和 UR 后端不会被关闭，遥操作输入由独立终端管理。")
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        if spin_thread.ident is not None:
            spin_thread.join()
        node.destroy_node()


if __name__ == "__main__":
    main()
