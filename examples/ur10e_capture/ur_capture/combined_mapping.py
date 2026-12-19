"""Limited-range live check of the six GELLO joints and Robotiq trigger."""

import argparse
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from teleop_ur10e_rtde.preflight import dashboard_state
from teleoperation.cli.config import config_value, load_env_file

from ur_capture.base_mapping import mapped_step, stationary_joints, workspace_floor
from ur_capture.gello_capture import TRIGGER_PRESSED_TICKS
from ur_capture.gello_capture import TRIGGER_RELEASED_TICKS
from ur_capture.gello_kinematics import GelloKinematics
from ur_capture.gripper import Robotiq2F85SocketGripper
from ur_capture.gripper_trigger import closure
from ur_capture.gripper_trigger import trigger_released
from ur_capture.leader_serial import DEFAULT_SERIAL_PORT, leader_port, read_position


def sample(fd):
    started = time.monotonic()
    ticks = [read_position(fd, motor) for motor in range(1, 8)]
    if time.monotonic() - started > 0.3:
        raise TimeoutError("七路采样超过 300 ms，联动测试停止")
    return ticks


def target_joints(origin, leader_zero, ticks, signs):
    return [
        q + math.radians(mapped_step(start, now, sign)[1])
        for q, start, now, sign in zip(origin, leader_zero[:6], ticks[:6], signs, strict=True)
    ]


def follow_step(control, receiver, target, floor, model):
    current = stationary_joints(receiver)
    model.verify(current, receiver.getActualTCPPose())
    delta = [goal - q for goal, q in zip(target, current, strict=True)]
    largest = max(map(abs, delta))
    if largest < math.radians(0.2):
        return
    # Each blocking move has a finite nearby destination even if USB drops.
    scale = min(1.0, math.radians(0.7) / largest)
    step = [q + scale * d for q, d in zip(current, delta)]
    for fraction in (0.0, 0.5, 1.0):
        waypoint = [q + fraction * scale * d for q, d in zip(current, delta)]
        pose = model.pose(waypoint)
        if len(pose) != 6 or not all(map(math.isfinite, pose)) or pose[0] > -0.5 or pose[2] < floor:
            raise RuntimeError("组合目标超出 TCP 工作区")
    if not control.isJointsWithinSafetyLimits(step):
        raise RuntimeError("UR 拒绝组合关节目标")
    if not control.moveJ(step, math.radians(2), math.radians(5)):
        raise RuntimeError("UR 未完成联动测试步进")


def main():
    import rtde_receive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--robot-ip", default=config_value("ROBOT_IP", default="192.168.56.2"))
    parser.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--released-ticks", type=int, default=TRIGGER_RELEASED_TICKS)
    parser.add_argument("--pressed-ticks", type=int, default=TRIGGER_PRESSED_TICKS)
    args = parser.parse_args()
    if args.released_ticks == args.pressed_ticks:
        parser.error("扳机端点必须不同")
    config = load_env_file(Path(__file__).resolve().parents[1] / "gello.env")
    signs = [int(config_value(f"GELLO_J{i}_SIGN", config=config) or 0) for i in range(1, 7)]
    if any(sign not in (-1, 1) for sign in signs):
        raise ValueError("请在 config/teleop.env 中配置已确认的六轴方向")
    with ExitStack() as stack:
        fd = stack.enter_context(leader_port(args.serial_port))
        receiver = rtde_receive.RTDEReceiveInterface(args.robot_ip)
        stack.callback(receiver.disconnect)
        origin = stationary_joints(receiver)
        ticks = sample(fd)
        print(
            f"六轴方向 {signs}，小臂 ticks {ticks}，UR 关节角 {[round(math.degrees(q), 1) for q in origin]}",
            flush=True,
        )
        if not args.live:
            return
        if input("松开扳机，确认夹爪和整臂路径清空。输入 go 激活夹爪并开始联动：").strip() != "go":
            return
        if not trigger_released(sample(fd)[6], args):
            raise RuntimeError("请先松开扳机")
        state = dashboard_state(args.robot_ip, 29999, 2)
        if (
            state.running is not False
            or state.remote is not True
            or state.safetymode != "NORMAL"
            or state.robotmode != "RUNNING"
        ):
            raise RuntimeError(f"UR 未就绪或已有控制程序：{state}")
        import rtde_control

        control = rtde_control.RTDEControlInterface(args.robot_ip)
        stack.callback(control.disconnect)
        stack.callback(control.stopScript)
        model = GelloKinematics.read(args.robot_ip)
        model.verify(stationary_joints(receiver), receiver.getActualTCPPose())
        floor = workspace_floor(model)
        gripper = Robotiq2F85SocketGripper(args.robot_ip, timeout_sec=0.5)
        gripper.connect()
        stack.callback(gripper.disconnect)
        gripper.activate()
        status = gripper.status()
        if status["ACT"] != 1 or status["STA"] != 3 or status["FLT"]:
            raise RuntimeError(f"夹爪未就绪：{status}")
        stack.callback(gripper.stop)
        origin = stationary_joints(receiver)
        zero = sample(fd)
        if not trigger_released(zero[6], args):
            raise RuntimeError("取起点时请松开扳机")
        last_grip = status["PRE"] / 255
        print("已取当前姿态为零点。轻动小臂。扳机达到 10% 全闭，低于 10% 全开。Ctrl+C 结束。", flush=True)
        while True:
            ticks = sample(fd)
            target = target_joints(origin, zero, ticks, signs)
            follow_step(control, receiver, target, floor, model)
            # Refresh after a blocking joint move so a stale trigger cannot close the fingers.
            grip = closure(read_position(fd, 7), args)
            if abs(grip - last_grip) >= 0.03 or (grip == 0 and last_grip > 0):
                gripper.move(grip, speed=0.6, force=0.1)
                last_grip = grip


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("联动测试已结束")
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as error:
        sys.exit(f"联动测试停止：{error}")
