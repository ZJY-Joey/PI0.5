# ruff: noqa: PLC0415 -- keep hardware imports on the robot client only.
"""Chunk driver contract, keyboard labels and explicit acknowledgement collection."""

from contextlib import ExitStack
from contextlib import contextmanager
import os
import select
import sys
import termios
import time
import tty
from typing import Protocol

import numpy as np

from openpi.rlt.config import PROMPT
from openpi.rlt.stage2.config import RewardConfig
from openpi.rlt.stage2.safety import UR10eSafetyGuard

DEFAULT = RewardConfig()


class ChunkEnv(Protocol):
    def observe(self) -> dict: ...
    def execute(self, actions, check_stop) -> tuple[np.ndarray, list]: ...
    def stop_servo(self) -> None: ...


class InterventionSource(Protocol):
    def actions(self, obs: dict, count: int) -> np.ndarray: ...


class RewardProvider(Protocol):
    def poll(self, obs: dict) -> str | None: ...

    def poll_interrupt(self) -> str | None: ...


class CallbackRewardProvider:
    def __init__(self, callback):
        self.poll = callback

    def poll_interrupt(self):
        # Classification is once per fresh observation, never repeated on a stale frame.
        return None


class KeyboardRewardProvider:
    def __init__(self, c=DEFAULT):
        self.keys = {
            c.success: "success",
            c.failure: "failure",
            c.critical: "critical",
            c.intervene: "intervene",
            c.discard: "discard",
            c.stop: "stop",
        }
        self.jog = KeyboardIntervention()

    @contextmanager
    def listen(self):
        fd = sys.stdin.fileno()
        before = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            yield self
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, before)

    def poll_interrupt(self):
        return self.poll(None)

    def poll(self, obs):
        if select.select([sys.stdin], [], [], 0)[0]:
            key = os.read(sys.stdin.fileno(), 1)
            if key and key.decode(errors="ignore") in tuple("ikjluo[]"):
                self.jog.key = key.decode()
                return None
            return self.keys.get(key.decode(errors="ignore")) if key else "stop"
        return None


class MockUR10eChunkEnv:
    def __init__(self):
        self.state = np.zeros(7, dtype=np.float32)
        self.stopped = False

    def observe(self):
        return {
            "state": self.state.copy(),
            "prompt": PROMPT,
            "image": np.zeros((224, 224, 3), np.uint8),
            "wrist_image": np.zeros((224, 224, 3), np.uint8),
        }

    def execute(self, actions, check_stop):
        frames = []
        for action in actions:
            check_stop()
            self.state = action.copy()
            frames.append(self.observe())
        return actions.copy(), frames[:-1]

    def stop_servo(self):
        self.stopped = True


def collect_episode(
    client,
    env: ChunkEnv,
    reward: RewardProvider,
    intervention: InterventionSource | None = None,
    *,
    critical_only=False,
    max_steps=900,
):
    """Space switches at a chunk boundary. Esc interrupts execution; partial or discarded episodes never train."""
    meta = client.get_server_metadata()
    if not meta.get("training") or meta["rtc"]:
        raise ValueError("need Stage 2 training server without RTC")
    count = meta["execution_horizon"]
    human = False
    critical = not critical_only
    blocks = []
    pending = []
    guard = UR10eSafetyGuard()
    try:
        step = 0
        while step <= max_steps:
            obs = env.observe()
            event = pending.pop(0) if pending else reward.poll(obs)
            if event == "stop":
                raise KeyboardInterrupt
            if event == "discard":
                return {"transitions": 0}
            if event in ("success", "failure"):
                env.stop_servo()
                if not blocks:
                    return {"transitions": 0}
                return client.infer(
                    {
                        "episode": {
                            "blocks": blocks,
                            "identity": meta["identity"],
                            "success": event == "success",
                            "final": obs,
                        }
                    }
                )
            if event == "critical":
                critical = True
                blocks.clear()
            if event == "intervene":
                human = not human
                if isinstance(intervention, KeyboardIntervention):
                    intervention.key = None
                if human and intervention is None:
                    raise RuntimeError("no intervention source configured, stopping")
            if step + count > max_steps:
                return {"transitions": 0}

            def check_stop():
                key = reward.poll_interrupt()
                if key == "stop":
                    raise KeyboardInterrupt
                if key:
                    pending.append(key)

            result = client.infer(dict(obs, record=True, vla_only=not critical or human))
            source = "warmup" if result["mode"] == "vla_only" else "online"
            actions = result["actions"][:count]
            if human:
                actions = np.asarray(intervention.actions(obs, count), dtype=np.float32)
                source = "human"
            if actions.shape != (count, 7) or guard.reason(actions, obs["state"], actions):
                raise ValueError("unsafe execution request")
            check_stop()
            # A label or takeover during inference invalidates this unexecuted prediction.
            if pending:
                env.stop_servo()
                continue
            executed, frames = env.execute(actions, check_stop)
            step += count
            if critical:
                blocks.append(
                    {
                        "decision": result["decision"],
                        "source": source,
                        "executed": executed,
                        "intermediate": frames,
                        "update_step": result.get("step"),
                    }
                )
    except KeyboardInterrupt:
        env.stop_servo()
        client.infer({"checkpoint": True})
        raise
    finally:
        env.stop_servo()
    return {"transitions": 0}


class KeyboardIntervention:
    """One small translation or gripper adjustment per key. No input holds the measured pose."""

    def __init__(self):
        self.key = None

    def actions(self, obs, count):
        target = np.tile(obs["state"], (count, 1)).copy()
        if self.key:
            index = "ikjluo[]".index(self.key)
            axis = (0, 1, 2, 6)[index // 2]
            increment = 0.00025 if axis < 3 else 0.01
            target[:, axis] += np.arange(1, count + 1) * increment * (-1 if index % 2 else 1)
            self.key = None
        return target


class BackendChunkEnv:
    """Stop-and-go via the existing ROS capture backend. Never issue a second block without completion."""

    def __init__(self, stack, args):
        from teleoperation.capture.camera_service import CameraServiceClient

        from examples.ur10e_basket import manual_chunk_ur10e as robot

        self.robot = robot
        self.driver = None
        self.camera = CameraServiceClient(
            host=args.camera_host,
            port=args.camera_port,
            authkey=os.environ.get("CAMERA_SERVICE_AUTHKEY", "teleoperation-camera-v1"),
        )
        self.camera.connect()
        stack.callback(self.camera.close)
        self.get_offset = stack.enter_context(robot.monitor_active_tcp_offset(args.robot_ip))
        self.offset = self.get_offset()
        self.workspace = np.asarray(args.workspace).reshape(3, 2) if args.workspace else None
        if self.workspace is not None and (
            not np.isfinite(self.workspace).all() or (self.workspace[:, 0] >= self.workspace[:, 1]).any()
        ):
            raise ValueError("invalid tool TCP box")
        self.sequence = -1
        self.session = None
        stack.callback(self.stop_servo)

    def verify_offset(self):
        if max(self.robot.endpoint_error(self.offset, self.get_offset())) > 1e-6:
            raise RuntimeError("active TCP changed")

    def observe(self):
        from openpi.shared.ur10e_cameras import rgb224
        from openpi.shared.ur10e_pose import pose_on_home_branch

        self.stop_servo()
        self.session = ExitStack()
        self.driver = self.robot.PolicyBackendClient(self.session)
        if not self.driver.supports_final_block:
            raise RuntimeError("capture backend requires policy_final_block support")
        pair = self.camera.wait_next_pair(self.sequence, timeout_sec=1)
        if pair.pair_sequence <= self.sequence:
            raise RuntimeError("stale camera pair")
        self.sequence = pair.pair_sequence
        self.state, stamp = self.driver.state()
        self.verify_offset()
        self.capture = min(
            stamp, pair.opst_frame.capture_monotonic_ns / 1e9, pair.wrist_frame.capture_monotonic_ns / 1e9
        )
        if not 0 <= time.monotonic() - self.capture <= 0.25:
            raise RuntimeError("stale observation")
        return {
            "image": rgb224(pair.opst_frame.bgr[..., ::-1]),
            "wrist_image": rgb224(pair.wrist_frame.bgr[..., ::-1]),
            "state": pose_on_home_branch(self.robot.offset_pose(self.state, self.offset, inverse=True)),
            "prompt": PROMPT,
        }

    def execute(self, actions, check_stop):
        self.verify_offset()
        targets = self.robot.offset_pose(actions, self.offset)
        self.robot.validate_targets(targets, self.state[:6], self.workspace, 0.005, 0.05)
        if not 0 <= time.monotonic() - self.capture <= 0.25:
            raise RuntimeError("stale prediction")
        self.driver.submit(targets, self.capture, self.capture, len(actions), 0, self.workspace, final=True)
        while True:
            check_stop()
            event = self.driver.poll()
            if not event:
                continue
            if event["kind"] == "complete" and event["steps"] == len(actions):
                self.stop_servo()
                return actions.copy(), [None] * (len(actions) - 1)
            if event["kind"] != "started":
                raise RuntimeError(f"unconfirmed execution: {event}")

    def stop_servo(self):
        if self.session:
            self.session.close()
            self.session = None
            self.driver = None
