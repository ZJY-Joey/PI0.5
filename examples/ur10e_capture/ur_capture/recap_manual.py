"""Explicit, terminal GELLO intervention. Only the policy backend owns the robot."""

import time

from ur_capture.gello_capture import trigger_fraction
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
    threshold = reply.get("trigger_threshold")
    if threshold is not None:
        print(f"接管后扳机达到 {threshold:.0%} 全闭，低于 {threshold:.0%} 全开。接管时保持原夹爪指令。", flush=True)
    grip = reply["grip"] / 255
    print(f"模型已暂停。请保持 GELLO 静止并匹配扳机闭合度 {grip:.0%}，按 Enter 接管，空格结束。", flush=True)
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
                trigger = trigger_fraction(ticks[6])
                if abs(trigger - grip) > 0.03:
                    print(f"当前扳机 {trigger:.0%}，请匹配后再按 Enter。", flush=True)
                    continue
            verify_offset()
            backend.send_control("manual", hand_seq=seq, ticks=ticks, sample_ns=stamp, confirmed=seq == 0)
            seq += 1
