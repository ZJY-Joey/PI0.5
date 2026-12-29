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
from openpi.rlt.stage2.config import RTC_LEAD
from openpi.rlt.stage2.config import RewardConfig
from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.rtc_rollout import ObservationTimeout
from openpi.rlt.stage2.rtc_rollout import run_segment
from openpi.rlt.stage2.safety import UR10eSafetyGuard

DEFAULT = RewardConfig()
TCP_LIMITS = SafetyConfig()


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


def rollout_steps(meta, *, train_rtc=False):
    if not meta.get("training") or meta.get("rtc") is not train_rtc:
        raise ValueError("Stage 2 training server and rollout RTC settings must match")
    if train_rtc and (meta.get("rtc_mode") != "v2" or meta.get("rlt_rtc_lead") != RTC_LEAD):
        raise ValueError("Missing RLT RTC V2 training support")
    count = meta.get("execution_horizon")
    if type(count) is not int or count not in (10, 20) or meta.get("action_horizon") != 50:
        raise ValueError("Stage 2 requires a 50-step prediction and a fixed 10- or 20-step block")
    return count


def collect_episode(
    client,
    env: ChunkEnv,
    reward: RewardProvider,
    intervention: InterventionSource | None = None,
    *,
    critical_only=False,
    train_rtc=False,
    max_steps=900,
):
    """Space switches at a chunk boundary. Esc interrupts execution; partial or discarded episodes never train."""
    meta = client.get_server_metadata()
    count = rollout_steps(meta, train_rtc=train_rtc)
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
                if not blocks:
                    return {"transitions": 0}
                episode = {"blocks": blocks, "identity": meta["identity"], "success": event == "success", "final": obs}
                # Freeze the label and final observation before releasing the session. Never hold it during training.
                env.stop_servo()
                return client.infer({"episode": episode})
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

            if train_rtc and not human:
                segment, key = run_segment(client, env, reward, obs, count, max_steps - step, vla_only=not critical)
                if key == "discard":
                    return {"transitions": 0}
                step += len(segment) * count
                if critical:
                    blocks.extend(segment)
                if key:
                    pending.append(key)
                continue

            def check_stop():
                key = reward.poll_interrupt()
                if key == "stop":
                    raise KeyboardInterrupt
                if key:
                    pending.append(key)

            result = client.infer(dict(obs, record=True, vla_only=not critical or human))
            source = "warmup" if result["mode"] == "vla_only" else "online"
            if np.shape(result["actions"]) != (50, 7) or not np.isfinite(result["actions"]).all():
                raise ValueError("Expected a finite (50, 7) prediction")
            actions = result["actions"][:count]
            if human:
                actions = np.asarray(intervention.actions(obs, count), dtype=np.float32)
                source = "human"
            if actions.shape != (count, 7) or guard.reason(actions, obs["state"], actions):
                raise ValueError("unsafe execution request")
            check_stop()
            # No block is active here. Re-observe in the same session before applying a pending key.
            if pending:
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
    """One rlt_chunk_v1 session per episode. Only a settled, acknowledged block enters replay."""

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
        self.completed_at = None
        stack.callback(self.stop_servo)

    def verify_offset(self):
        if max(self.robot.endpoint_error(self.offset, self.get_offset())) > 1e-6:
            raise RuntimeError("active TCP changed")

    @staticmethod
    def _age_message(pair, stamp, now):
        base = now - pair.opst_frame.capture_monotonic_ns / 1e9
        wrist = now - pair.wrist_frame.capture_monotonic_ns / 1e9
        feedback = "" if stamp is None else f" state={(now - stamp) * 1000:.1f} ms"
        return (
            f"stale observation: pair={pair.pair_sequence} "
            f"opst={base * 1000:.1f} ms wrist={wrist * 1000:.1f} ms{feedback}"
        )

    def _fresh_pair(self, stamp):
        # wait_next_pair(-1) returns the oldest buffered pair. Start at the live edge.
        rtc = stamp is not None
        deadline = stamp + 1 / 30 if rtc else time.monotonic() + 1
        pair = self.camera.latest_pair()
        previous = self.sequence
        while True:
            if pair.pair_sequence < previous:
                raise RuntimeError("camera sequence regressed")
            now = time.monotonic()
            base = pair.opst_frame.capture_monotonic_ns / 1e9
            wrist = pair.wrist_frame.capture_monotonic_ns / 1e9
            capture = min(base, wrist)
            settled = self.completed_at is None or capture >= self.completed_at
            # At 30 Hz allow one tick for a newer pair. Leave 150 ms of the
            # existing 250 ms age limit for the RTC inference and submission.
            age_limit = 0.100 if rtc else 0.25
            if (
                pair.pair_sequence > self.sequence
                and settled
                and max(base, wrist) <= now + 1e-9
                and now - capture < age_limit
            ):
                return pair, capture
            remaining = deadline - now
            if remaining <= 0 or (not rtc and now - capture >= 0.25):
                raise ObservationTimeout(self._age_message(pair, stamp, now))
            previous = pair.pair_sequence
            try:
                pair = self.camera.wait_next_pair(previous, timeout_sec=remaining)
            except TimeoutError as exc:
                raise ObservationTimeout(self._age_message(pair, stamp, time.monotonic())) from exc
            if pair.pair_sequence <= previous:
                raise ObservationTimeout(self._age_message(pair, stamp, time.monotonic()))

    def observe(self, *, prefetch=None):
        from openpi.shared.ur10e_cameras import rgb224
        from openpi.shared.ur10e_pose import pose_on_home_branch

        if self.session is None:
            self.session = ExitStack()
            self.driver = self.robot.PolicyBackendClient(self.session)
            if not self.driver.supports_rlt_chunk:
                self.stop_servo()
                raise RuntimeError(
                    "ROS backend lacks rlt_chunk_v1. Update and restart devel/rlt-online-rl before rollout."
                )
        # A live RTC prefetch cannot spend the normal one-second post-settle wait
        # on a camera. Keep its original feedback timestamp and reserve time for inference.
        if prefetch is not None:
            self.state = np.asarray(prefetch["state"], dtype=float)
            stamp = prefetch["capture"]
            if self.state.shape != (7,) or not np.isfinite(self.state).all():
                raise RuntimeError("Invalid RTC state")
            age = time.monotonic() - stamp
            if not 0 <= age < 0.25:
                raise ObservationTimeout(f"Invalid or stale RTC state ({age * 1000:.1f} ms)")
        pair, capture = self._fresh_pair(None if prefetch is None else stamp)
        if prefetch is None:
            self.state, stamp = self.driver.state()
        self.verify_offset()
        self.capture = min(stamp, capture)
        now = time.monotonic()
        if not 0 <= now - stamp < 0.25 or not -1e-9 <= now - capture < 0.25:
            raise ObservationTimeout(self._age_message(pair, stamp, now))
        self.sequence = pair.pair_sequence
        return {
            "image": rgb224(pair.opst_frame.bgr[..., ::-1]),
            "wrist_image": rgb224(pair.wrist_frame.bgr[..., ::-1]),
            "state": pose_on_home_branch(self.robot.offset_pose(self.state, self.offset, inverse=True)),
            "prompt": PROMPT,
        }

    def execute(self, actions, check_stop):
        self.verify_offset()
        targets = self.robot.offset_pose(actions, self.offset)
        self.robot.validate_targets(
            targets, self.state[:6], self.workspace, TCP_LIMITS.max_step_m, TCP_LIMITS.max_step_rad
        )
        if not 0 <= time.monotonic() - self.capture <= 0.25:
            raise RuntimeError("stale prediction")
        session = self.driver.session
        seq = self.driver.submit_rlt(targets, self.capture, len(actions), self.workspace)
        expected = "started"
        while True:
            check_stop()
            event = self.driver.poll()
            if not event:
                continue
            if (
                event.get("session") != session
                or type(event.get("seq")) is not int
                or event["seq"] != seq
                or event.get("kind") != expected
                or type(event.get("offset")) is not int
                or event["offset"] != 0
                or type(event.get("steps")) is not int
                or event["steps"] != len(actions)
            ):
                raise RuntimeError(f"Unconfirmed rlt_chunk_v1 execution: {event}")
            if expected == "complete":
                self.completed_at = time.monotonic()
                return actions.copy(), [None] * (len(actions) - 1)
            expected = "complete"

    def stop_servo(self):
        if self.session:
            self.session.close()
            self.session = None
            self.driver = None
            self.completed_at = None
