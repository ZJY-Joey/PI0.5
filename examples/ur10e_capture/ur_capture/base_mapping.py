"""Operator-triggered, single-step leader joint mapping check."""

import argparse
import math
import sys
from pathlib import Path

from teleop_ur10e_rtde.preflight import dashboard_state
from teleoperation.cli.config import config_value, load_env_file

from ur_capture.gello_kinematics import GelloKinematics
from ur_capture.leader_serial import DEFAULT_SERIAL_PORT, leader_port, read_position

JOINT_NAMES = {1: "底座", 2: "肩关节", 3: "肘关节", 4: "第一腕关节", 5: "第二腕关节", 6: "第三腕关节"}


def mapped_step(start, end, sign):
    ticks = (end - start + 2048) % 4096 - 2048
    degrees = ticks * 360 / 4096
    if abs(degrees) > 15:
        raise ValueError("小臂转动超过 15°，请重新取起点")
    return degrees, sign * max(-3.0, min(3.0, degrees))


def stationary_joints(receiver):
    q = list(receiver.getActualQ())
    speeds = receiver.getActualQd()
    if (
        not receiver.isConnected()
        or len(q) != 6
        or len(speeds) != 6
        or not all(math.isfinite(v) for v in q)
        or not all(abs(v) < 0.005 for v in speeds)
    ):
        raise RuntimeError("请确认 UR 保持静止且反馈正常")
    return q


def workspace_floor(model):
    config = load_env_file("config/training_capture.env")
    initial = [float(v) for v in config["ROBOT_INITIAL_JOINTS_RAD"].split(",")]
    max_drop = float(config["ROBOT_MAX_DOWNWARD_DELTA_M"])
    if len(initial) != 6 or not all(map(math.isfinite, initial)) or not 0 < max_drop < math.inf:
        raise ValueError("请检查采集起点和高度限制")
    home_pose = model.pose(initial)
    if len(home_pose) != 6 or not all(map(math.isfinite, home_pose)):
        raise RuntimeError("无法计算采集起点高度")
    return home_pose[2] - max_drop


def single_step(receiver, host, reference, delta, axis=1):
    import rtde_control

    state = dashboard_state(host, 29999, 2)
    if (
        state.running is not False
        or state.remote is not True
        or state.safetymode != "NORMAL"
        or state.robotmode != "RUNNING"
    ):
        raise RuntimeError(f"请检查 UR 远程模式、安全状态和已有程序：{state}")
    control = rtde_control.RTDEControlInterface(host)
    try:
        current = stationary_joints(receiver)
        if any(abs(a - b) > math.radians(0.2) for a, b in zip(current, reference)):
            raise RuntimeError("UR 已偏离测试起点，请重新取起点")
        target = current.copy()
        idx = axis - 1
        target[idx] = reference[idx] + math.radians(delta)
        model = GelloKinematics.read(host)
        model.verify(current, receiver.getActualTCPPose())
        floor_z = workspace_floor(model)
        for step in range(11):
            waypoint = current.copy()
            waypoint[idx] += (target[idx] - current[idx]) * step / 10
            pose = model.pose(waypoint)
            if (
                len(pose) != 6
                or not all(math.isfinite(v) for v in pose)
                or pose[0] > -0.5
                or pose[2] < floor_z
            ):
                raise RuntimeError(f"J{axis} 测试路径超出 TCP 工作区")
        if not control.isJointsWithinSafetyLimits(target):
            raise RuntimeError("UR 控制器拒绝该关节目标")
        if not control.moveJ(target, math.radians(2), math.radians(5)):
            raise RuntimeError(f"UR 未完成 J{axis} 测试")
        measured = stationary_joints(receiver)
        errors = [math.degrees(a - b) for a, b in zip(measured, target)]
        print(
            f"J{axis} 实测位移 {math.degrees(measured[idx] - reference[idx]):+.2f}°，目标位移 {delta:+.2f}°"
        )
        if max(abs(v) for v in errors) > 0.2:
            raise RuntimeError(f"关节反馈偏差超过 0.2°：{errors}")
    finally:
        try:
            control.stopScript()
        finally:
            control.disconnect()


def main():
    import rtde_receive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--axis", type=int, choices=tuple(JOINT_NAMES), default=1)
    parser.add_argument("--sign", type=int, choices=(-1, 1))
    parser.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--robot-ip", default="192.168.56.2")
    args = parser.parse_args()
    axis = args.axis
    trial_sign = "-1" if axis == 3 else "1"
    sign = (
        args.sign
        if args.sign is not None
        else int(
            config_value(
                f"GELLO_J{axis}_SIGN",
                config=load_env_file(Path(__file__).resolve().parents[1] / "gello.env"),
                default=trial_sign,
            )
        )
    )
    if sign not in (-1, 1):
        parser.error("关节方向必须是 1 或 -1")
    joint_name = JOINT_NAMES[axis]
    with leader_port(args.serial_port) as fd:
        receiver = rtde_receive.RTDEReceiveInterface(args.robot_ip)
        try:
            input("小臂与 UR 静止后，按回车记录当前起点：")
            reference = stationary_joints(receiver)
            start = read_position(fd, axis)
            input(f"小幅转动小臂{joint_name}约 3°，保持并按回车：")
            degrees, delta = mapped_step(start, read_position(fd, axis), sign)
            print(f"小臂 J{axis} 位移 {degrees:+.2f}°，UR J{axis} 计划位移 {delta:+.2f}°")
            if abs(delta) < 0.3:
                print("位移太小，请重新测试。")
            elif args.live:
                while True:
                    answer = input(f"路径清空后，键入 j{axis} 再按回车执行；输入 q 退出：").strip().lower()
                    if answer == "q":
                        print("已取消本次转动。")
                        break
                    if answer == f"j{axis}":
                        print("已确认，正在检查控制器并准备执行。", flush=True)
                        single_step(receiver, args.robot_ip, reference, delta, axis)
                        break
                    print("尚未发送运动指令。")
        finally:
            receiver.disconnect()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f"测试结束：{exc}")
