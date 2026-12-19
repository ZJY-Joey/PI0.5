"""Test just the Robotiq gripper using the USB leader's Dynamixel ID 7."""

from __future__ import annotations

import argparse
import math
import sys
import time

from ur_capture.gello_capture import TRIGGER_PRESSED_TICKS
from ur_capture.gello_capture import TRIGGER_RELEASED_TICKS
from ur_capture.gello_capture import trigger_closure
from ur_capture.gello_capture import trigger_fraction
from ur_capture.gripper import Robotiq2F85SocketGripper
from ur_capture.leader_serial import DEFAULT_SERIAL_PORT, leader_port, read_position


def read_trigger(fd: int) -> int:
    return read_position(fd, 7)


def closure(ticks: int, args: argparse.Namespace) -> float:
    return trigger_closure(ticks, args.released_ticks, args.pressed_ticks)


def trigger_released(ticks: int, args: argparse.Namespace) -> bool:
    return trigger_fraction(ticks, args.released_ticks, args.pressed_ticks) < 0.03


def run_trigger(
    fd: int,
    args: argparse.Namespace,
    gripper: Robotiq2F85SocketGripper | None = None,
) -> None:
    previous_target = 0.0
    started = time.monotonic()
    next_report = started
    while not args.seconds or time.monotonic() - started < args.seconds:
        ticks = read_trigger(fd)
        target = closure(ticks, args)
        if gripper and target != previous_target:
            gripper.move(target, speed=args.speed, force=0.1)
            previous_target = target
        if time.monotonic() >= next_report:
            actual = f" actual_pos={gripper.actual_position()}/255" if gripper else ""
            print(f"trigger_ticks={ticks} target_closure={target:.2f}{actual}", flush=True)
            next_report = time.monotonic() + 0.2
        time.sleep(0.065)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-port", default=DEFAULT_SERIAL_PORT)
    parser.add_argument("--robot-ip", default="192.168.56.2")
    parser.add_argument("--gripper-port", type=int, default=63352)
    parser.add_argument("--released-ticks", type=int, default=TRIGGER_RELEASED_TICKS)
    parser.add_argument("--pressed-ticks", type=int, default=TRIGGER_PRESSED_TICKS)
    parser.add_argument(
        "--speed", type=float, default=0.6, help="Normalized gripper speed (0 to 1, default %(default)s)."
    )
    parser.add_argument("--seconds", type=float, default=0.0, help="Run time, 0 means until Ctrl+C.")
    parser.add_argument("--live", action="store_true", help="Activate and move the physical gripper.")
    args = parser.parse_args()
    if not 0.0 <= args.speed <= 1.0:
        parser.error("--speed must be in [0, 1]")
    if args.released_ticks == args.pressed_ticks:
        parser.error("trigger endpoints must differ")
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and non-negative")

    try:
        with leader_port(args.serial_port) as fd:
            if not args.live:
                print("只读模式。请扣动扳机，观察 target_closure。", flush=True)
                run_trigger(fd, args)
                return 0
            if not trigger_released(read_trigger(fd), args):
                raise RuntimeError("启动前请松开扳机")
            gripper = Robotiq2F85SocketGripper(args.robot_ip, port=args.gripper_port, timeout_sec=0.5)
            gripper.connect()
            try:
                print("正在激活夹爪，请保持松开扳机。", flush=True)
                gripper.activate()
                status = gripper.status()
                if status["ACT"] != 1 or status["STA"] != 3 or status["FLT"]:
                    raise RuntimeError(f"夹爪未就绪：{status}")
                if not trigger_released(read_trigger(fd), args):
                    raise RuntimeError("扳机在激活期间移动，请松开后重启测试")
                print("夹爪已就绪。扳机达到 10% 全闭，低于 10% 全开。", flush=True)
                try:
                    run_trigger(fd, args, gripper)
                finally:
                    try:
                        gripper.stop()
                    except (OSError, RuntimeError) as exc:
                        print(f"夹爪停止指令发送失败：{exc}", file=sys.stderr)
            finally:
                gripper.disconnect()
    except KeyboardInterrupt:
        print("\n测试已结束。", flush=True)
    except (OSError, RuntimeError) as exc:
        print(f"测试终止：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
