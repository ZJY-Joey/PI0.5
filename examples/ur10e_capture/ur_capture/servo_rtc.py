"""Schedule CBR predictions on the ROS backend at native or double rate."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_HZ = 60
INFERENCE_HZ = 7
FIRST_TICKS = 12
MIN_LEAD = 9
MAX_LEAD = 10
PREFIX = 5
SERVO_GAIN = 250.0
# Two-tick raised cosine: apply 1/4, then 3/4 of the new pose.
BLEND_WEIGHTS = np.array([0.25, 0.75])[:, None]


def interpolate(start, actions):
    """Shortest-arc half rotations, linear XYZ, and no early changes to the gripper."""
    poses = np.vstack((start, actions))
    previous = Rotation.from_rotvec(poses[:-1, 3:6])
    delta = Rotation.from_rotvec(poses[1:, 3:6]) * previous.inv()
    output = np.repeat(actions, 2, axis=0).astype(float)
    output[::2, :3] = (poses[:-1, :3] + actions[:, :3]) / 2
    output[::2, 3:6] = (Rotation.from_rotvec(delta.as_rotvec() / 2) * previous).as_rotvec()
    output[::2, 6] = poses[:-1, 6]
    return output


def blend_handoff(previous, incoming):
    """Blend aligned future poses in place, preserving the incoming gripper timing."""
    count = min(len(BLEND_WEIGHTS), len(previous), len(incoming))
    if not count:
        return
    old = previous[:count]
    new = incoming[:count]
    weights = BLEND_WEIGHTS[:count]
    new[:, :3] = old[:, :3] + weights * (new[:, :3] - old[:, :3])
    # Relative rotations avoid the long path when rotvecs straddle +/- pi.
    start = Rotation.from_rotvec(old[:, 3:6])
    delta = Rotation.from_rotvec(new[:, 3:6]) * start.inv()
    new[:, 3:6] = (Rotation.from_rotvec(weights * delta.as_rotvec()) * start).as_rotvec()


@dataclass(frozen=True)
class Chunk:
    seq: int
    capture: float
    start: int
    lead: int
    elapsed: int
    latency_ms: float
    offset: int = 0


class CbrRTC:
    """Use the original CBR action queue. Only this backend can dispatch to RTDE."""

    hz = 30

    def __init__(self, start, actions, capture, max_steps, *, stale_after=0.25):
        # Optional dependency for CBR only. Never import the hardware runner.
        from ur10e_pi05_rtc.async_controller import AsyncRTCActionQueue
        from ur10e_pi05_rtc.async_controller import RTCExecutionConfig
        from ur10e_pi05_rtc.contract import pose_on_home_branch

        # Native 30 Hz requests share the backend freshness limit, independent of the 60 Hz lead.
        self.stale_after = stale_after
        self.unwrap = pose_on_home_branch
        self.queue = AsyncRTCActionQueue(
            RTCExecutionConfig(
                fps=self.hz,
                action_horizon=50,
                execution_horizon=15,
                max_delay_steps=15,
                ema_blend_steps=2,
                safety_max_pos_step_m=0.015,
                safety_max_rot_step_rad=math.radians(4.5),
            )
        )
        cid, cursor, _, _ = self.queue.prepare_inference_request()
        self.queue.commit_new_chunk(self.unwrap(actions), cid, cursor, elapsed_steps_override=0)
        self.queue.seed_last_action(self.unwrap(start))
        self.limit = max_steps
        self.tick = 0
        self.active = Chunk(1, capture, 0, 0, 0, 0.0)
        self.pending = None
        self.last_grip = None
        self.last_grip_time = 0.0

    @property
    def finished(self):
        return self.tick == self.limit

    def request(self, now):
        if self.pending is not None:
            if now >= self.pending[1] + self.stale_after:
                raise TimeoutError("CBR inference missed the response deadline")
            return None
        if not self.queue.should_request_chunk():
            return None
        if self.limit is not None and self.tick + self.queue.estimate_delay_steps() >= self.limit:
            return None
        cid, cursor, remaining, delay = self.queue.prepare_inference_request()
        self.pending = self.tick, now, cid, cursor, delay
        return remaining[:delay]

    def accept(self, seq, actions, capture, anchor, now):
        if self.pending is None or anchor != self.pending[1]:
            raise ValueError("Unexpected CBR response")
        tick, started, cid, cursor, lead = self.pending
        latency = now - started
        if not started <= now < started + self.stale_after:
            raise TimeoutError("Expired CBR response")
        result = self.queue.commit_new_chunk(self.unwrap(actions), cid, cursor)
        elapsed = self.tick - tick
        if not result["accepted"] or result["actual_delay"] != elapsed:
            raise RuntimeError("CBR queue lost synchronization")
        self.active = Chunk(seq, capture, self.tick, lead, elapsed, latency * 1000, elapsed)
        self.pending = None

    def next_target(self):
        index = self.active.offset + self.tick - self.active.start
        if index >= self.queue.cfg.action_horizon:
            raise RuntimeError("CBR prediction horizon exhausted")
        action = self.queue.pop_action()
        if action is None or not np.isfinite(action).all():
            raise RuntimeError("Invalid CBR target")
        return action, index

    def advance(self):
        self.tick += 1

    def grip_due(self, closure, now):
        # Match the CBR gripper deadband, minimum interval and open/closed edges.
        previous = self.last_grip
        if previous is not None:
            if now - self.last_grip_time < 0.1:
                return False
            edge = closure <= 0.02 < previous or closure >= 0.98 > previous
            if not edge and abs(closure - previous) < 0.05:
                return False
        self.last_grip = closure
        self.last_grip_time = now
        return True


class ServoRTC:
    """Only the servo thread replaces future targets. All indices here are control ticks."""

    hz = CONTROL_HZ

    def __init__(self, start, actions, capture, max_steps):
        self.plan = interpolate(start, actions)
        self.limit = None if max_steps is None else 2 * max_steps
        self.last = start
        self.tick = 0
        self.next_due = float(FIRST_TICKS - MAX_LEAD)
        self.lead = MAX_LEAD
        self.latencies = deque(maxlen=16)
        self.pending = None
        self.chunks = deque([Chunk(1, capture, 0, 0, 0, 0.0)])

    @property
    def finished(self):
        return self.tick == self.limit

    @property
    def active(self):
        return self.chunks[0]

    def request(self, now):
        if self.pending is not None:
            tick, started, _ = self.pending
            if self.tick - tick >= MAX_LEAD or now - started > MAX_LEAD / CONTROL_HZ:
                raise TimeoutError("RTC response missed the 10-tick deadline")
            return None
        if self.tick < round(self.next_due) or (self.limit is not None and self.tick + self.lead >= self.limit):
            return None
        if len(self.plan) < self.lead:
            raise RuntimeError("RTC horizon exhausted")
        self.pending = self.tick, now, self.lead
        self.next_due += CONTROL_HZ / INFERENCE_HZ
        if self.next_due <= self.tick:
            self.next_due = self.tick + CONTROL_HZ / INFERENCE_HZ
        # Align five native samples backwards from the boundary for either lead.
        return self.plan[(self.lead - 1) % 2 : self.lead : 2].copy()

    def accept(self, seq, actions, capture, anchor, now):
        if self.pending is None or anchor != self.pending[1]:
            raise ValueError("Unexpected RTC response")
        tick, started, lead = self.pending
        elapsed = self.tick - tick
        latency = now - started
        if not 0 <= latency <= MAX_LEAD / CONTROL_HZ or elapsed > MAX_LEAD:
            raise TimeoutError("Stale RTC response after 10 control ticks")
        self.latencies.append(latency)
        p90 = sorted(self.latencies)[math.ceil(0.9 * len(self.latencies)) - 1]
        self.lead = min(MAX_LEAD, max(MIN_LEAD, math.ceil(p90 * CONTROL_HZ) + 1))
        if elapsed > lead:
            self.lead = MAX_LEAD
        # Keep every committed target. A one-tick overrun skips the expired midpoint.
        left = max(0, lead - elapsed)
        start = self.plan[left - 1] if left else self.last
        boundary = self.tick + left
        if boundary <= self.chunks[-1].start:
            raise ValueError("Non-monotonic RTC handoff")
        tail = interpolate(start, actions[PREFIX:])[max(0, elapsed - lead) :]
        blend_handoff(self.plan[left:], tail)
        self.plan = np.vstack((self.plan[:left], tail))
        self.chunks.append(Chunk(seq, capture, boundary, lead, elapsed, latency * 1000, PREFIX))
        if not left:
            self.chunks.popleft()
        self.pending = None

    def next_target(self):
        if not len(self.plan):
            raise RuntimeError("RTC prediction horizon exhausted")
        chunk = self.active
        index = chunk.offset + (self.tick - chunk.start + max(0, chunk.elapsed - chunk.lead)) // 2
        return self.plan[0], index

    def advance(self):
        self.last = self.plan[0]
        self.plan = self.plan[1:]
        self.tick += 1
        if len(self.chunks) > 1 and self.tick == self.chunks[1].start:
            self.chunks.popleft()
