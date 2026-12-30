"""Explicit, terminal GELLO intervention. Only the policy backend owns the robot."""

import time

from ur_capture.gello_capture import is_gripper_closed
from ur_capture.gello_capture import trigger_closure
from ur_capture.leader_serial import DEFAULT_SERIAL_PORT
from ur_capture.leader_serial import leader_port
from ur_capture.leader_serial import read_all_positions


def event(backend):
    reply = backend.poll()
    if reply and reply["kind"] == "error":
        raise RuntimeError(reply["error"])
    return reply or {}


def takeover(backend, keys, stopping, port, verify_offset):
    backend.send_control("hold")
    backend.trial.event("takeover_request")
    deadline = time.monotonic() + 1
    while not stopping():
        reply = event(backend)
        if reply.get("kind") == "held":
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("未收到后端暂停确认，拒绝人工输入")
    else:
        return
    controller_x = reply.get("offer_controller_x") is True
    if controller_x:
        print(
            "人工接管将不再使用固定 X ≤ -500 mm 限制。请确认 UR 安全平面及现场工作区允许本次移动。"
            "未确认请按空格结束。",
            flush=True,
        )
    closed = is_gripper_closed(reply["grip"] / 255)
    instruction = "夹爪闭合，请扣住扳机" if closed else "夹爪打开，请松开扳机"
    print(f"模型已暂停。{instruction}。保持 GELLO 静止，按 Enter 接管，空格结束。", flush=True)
    keys.confirm = False
    seq = 0
    due = time.monotonic()
    with leader_port(port or DEFAULT_SERIAL_PORT) as fd:
        while not stopping():
            reply = event(backend)
            if reply.get("kind") == "manual_limit":
                return
            if reply.get("kind") == "manual_ready":
                print("已接管，正在记录人工纠偏。按空格结束本轮。", flush=True)
            if time.monotonic() < due:
                continue
            stamp = time.monotonic_ns()
            ticks = read_all_positions(fd)
            due = stamp * 1e-9 + 1 / 30
            if stopping():
                return
            if seq == 0:
                if not keys.confirm:
                    continue
                keys.confirm = False
                if bool(trigger_closure(ticks[6])) != closed:
                    print(f"{instruction}后再按 Enter。", flush=True)
                    continue
            verify_offset()
            backend.send_control(
                "manual", hand_seq=seq, ticks=ticks, sample_ns=stamp,
                confirmed=seq == 0, confirm_controller_x=controller_x and seq == 0,
            )
            seq += 1
