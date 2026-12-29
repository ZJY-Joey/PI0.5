"""Check for a previous UR program before connecting the RLT controller."""

import math
import subprocess
import sys
import time


def check_no_controller(ip):
    """Do not interrupt a local process which still has a control connection."""
    sockets = subprocess.check_output(["ss", "-Htn", "state", "established", "dst", ip], text=True)
    for line in sockets.splitlines():
        port = line.split()[-1].rsplit(":", 1)[-1]
        if port in {"30001", "30002", "30003", "30004", "63352"}:
            raise RuntimeError(f"本机仍有连接占用机器人端口 {port}。未发送 stop。")


def check_still(receiver):
    """Require fresh stationary feedback and stationary targets before cleanup."""
    stamp = receiver.getTimestamp()
    for _ in range(5):
        time.sleep(0.1)
        now = receiver.getTimestamp()
        if not math.isfinite(now) or not now > stamp:
            raise RuntimeError("机器人反馈未更新。未发送 stop。")
        stamp = now
        for velocity in (receiver.getActualQd(), receiver.getTargetQd()):
            if len(velocity) != 6 or not all(abs(v) < 0.005 for v in velocity):
                raise RuntimeError("机械臂尚未静止。未发送 stop。")


def check_idle(ip):
    import rtde_receive

    check_no_controller(ip)
    receiver = rtde_receive.RTDEReceiveInterface(ip, 30.0)
    try:
        check_still(receiver)
    finally:
        receiver.disconnect()


def ready_to_start(ip, dashboard, send, *, auto_stop=False):
    """Only the Stage 2 launcher automatically cleans up an idle external script."""
    state = dashboard(ip, 29999, 2)
    if state.running is False:
        return
    if state.running is not True:
        raise RuntimeError("无法确认控制柜运行状态")
    print(f"控制柜仍在运行。示教器状态 {state.program_state}", flush=True)
    authorized = auto_stop
    if auto_stop:
        if (
            state.program_state.partition(" ")[0] != "STOPPED"
            or state.remote is not True
            or state.robotmode != "RUNNING"
            or state.safetymode != "NORMAL"
        ):
            raise RuntimeError("示教器或控制柜状态不允许自动清理。未发送 stop。")
        check_idle(ip)
    else:
        choice = input("确认可以停止当前程序后输入 stop · 回车重查 · q 取消 > ").strip()
        if choice not in ("", "stop"):
            raise InterruptedError("已取消。未启动后端")
        authorized = choice == "stop"
    current = dashboard(ip, 29999, 2)
    if current.running is False:
        return
    if (
        not authorized
        or current.running is not True
        or current.remote is not True
        or current.program_state != state.program_state
        or current.robotmode != "RUNNING"
        or current.safetymode != "NORMAL"
    ):
        raise RuntimeError("程序尚未停止或状态有变化。请重新核对")
    if auto_stop:
        check_no_controller(ip)
        print("机械臂已静止。自动发送 Dashboard stop 并等待确认…", flush=True)
    _, replies = send(ip, 29999, 2, ["stop"])
    print("控制柜", replies["stop"])
    for _ in range(12):
        if dashboard(ip, 29999, 2).running is False:
            return
        time.sleep(0.2)
    raise RuntimeError("控制柜未确认程序已停止。取消启动后端")


def main(ip):
    from teleop_ur10e_rtde.preflight import dashboard_query
    from teleop_ur10e_rtde.preflight import dashboard_state

    try:
        ready_to_start(ip, dashboard_state, dashboard_query, auto_stop=True)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"UR 后端未启动。{error}") from error


if __name__ == "__main__":
    main(sys.argv[1])
