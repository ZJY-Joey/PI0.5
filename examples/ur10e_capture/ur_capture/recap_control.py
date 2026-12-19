"""One-way GELLO handoff inside the existing single-owner UR backend."""

import time

import numpy as np

from ur_capture.gello_capture import RADIANS_PER_TICK
from ur_capture.gello_capture import TRIGGER_CLOSE_THRESHOLD
from ur_capture.gello_capture import GelloDeltas
from ur_capture.gello_capture import trigger_closure
from ur_capture.gello_capture import trigger_fraction


class RecapControl:
    """Keep controller readback separate from requested waypoints. Never restore an old plan."""

    def __init__(self, driver, emit, gains, signs, stale_after, grip_interval):
        self.driver = driver
        self.emit = emit
        self.gains = gains
        self.signs = signs
        self.stale = stale_after
        self.grip_interval = grip_interval
        self.mode = "model"
        self.pending = None
        self.count = 0
        self.hand_seq = -1
        self.deltas = GelloDeltas()
        self.takeover_trigger = 0.0
        self.last_grip_time = 0.0
        self.last_hand_time = 0.0
        self.workspace = None

    def observe(self, pose):
        grip = self.driver.read_gripper_actual_position()["open_positive"]
        state = [float(v) for v in (*pose, grip)]
        if not np.isfinite(state).all():
            raise RuntimeError("invalid measured state")
        return time.monotonic_ns(), state

    def dispatched(self, observation, dispatch, chunk, index, stamp):
        if self.pending is not None:
            raise RuntimeError("unconfirmed preceding command")
        self.pending = (observation, dispatch, chunk, index, stamp, self.mode)

    def confirm(self):
        if self.pending is None:
            return True
        (observed, state), sent, chunk, index, stamp, source = self.pending
        # Wait for a subsequent RTDE tick. Never substitute predicted targets on read errors.
        if time.monotonic() - sent < 0.008:
            return False
        receiver = self.driver._rtde_receive  # noqa: SLF001  # Shared backend RTDE connection
        next_stamp = receiver.getTimestamp()
        if not np.isfinite(next_stamp) or next_stamp <= stamp:
            if time.monotonic() - sent > 0.03:
                raise RuntimeError("stale controller feedback")
            return False
        applied = self.driver.read_applied_action()
        target = [float(v) for v in (*applied["target_tcp_pose_rotvec"], applied["gripper_action_open_positive"])]
        if len(target) != 7 or not np.isfinite(target).all():
            raise RuntimeError("invalid controller target")
        self.emit(
            "trace",
            command_id=self.count,
            source=source,
            state=state,
            observation_ns=observed,
            timestamp_ns=round(sent * 1e9),
            feedback_ns=time.monotonic_ns(),
            applied=target,
            chunk_id=chunk,
            action_index=index,
        )
        self.pending = None
        self.count += 1
        return True

    def hold(self, workspace):
        if self.mode != "model" or not self.count:
            raise RuntimeError("takeover requires an active, recorded policy")
        self.driver.stop_servo()
        self.mode = "hold"
        # An in-flight waypoint cannot be assigned a post-stop readback.
        self.dropped = int(self.pending is not None)
        self.pending = None
        self.workspace = workspace
        if not self.driver.gello_speed_limit_enabled or not np.isin(self.signs, [-1, 1]).all():
            raise RuntimeError("check calibrated GELLO signs and speed limits")
        self.grip = int(self.driver.read_applied_action()["gripper_status"]["PRE"])
        if not 0 <= self.grip <= 255:
            raise RuntimeError("bad gripper feedback")
        self.held_since = time.monotonic()
        self.emit(
            "held",
            grip=self.grip,
            dropped=self.dropped,
            trigger_threshold=TRIGGER_CLOSE_THRESHOLD,
        )

    def human(self, message, stamp, pose):
        if self.mode not in ("hold", "human") or self.pending is not None:
            raise RuntimeError("unexpected manual command")
        now = time.monotonic()
        seq, ticks, sampled = message["hand_seq"], message["ticks"], message["sample_ns"] * 1e-9
        if (
            type(seq) is not int
            or seq != self.hand_seq + 1
            or len(ticks) != 7
            or any(type(v) is not int for v in ticks)
        ):
            raise RuntimeError("invalid GELLO sequence")
        if not (self.held_since < sampled <= now and now - sampled < self.stale):
            raise RuntimeError("stale GELLO sample")
        if seq and not 0.015 <= sampled - self.last_hand_time <= self.stale:
            raise RuntimeError("GELLO sampling discontinuity")
        if not 0 <= ticks[6] < 4096:
            raise RuntimeError("invalid trigger")
        delta = self.deltas.update(ticks[:6]) * self.signs * self.gains * RADIANS_PER_TICK
        if self.workspace is not None and (
            (pose[:3] < self.workspace[:, 0]).any() or (pose[:3] > self.workspace[:, 1]).any()
        ):
            raise RuntimeError("manual state outside requested workspace")
        if seq == 0:
            trigger = trigger_fraction(ticks[6])
            if message.get("confirmed") is not True or abs(trigger - self.grip / 255) > 0.03 or np.any(delta):
                raise RuntimeError("confirm takeover with matched trigger")
            self.driver.rebase_gello()
            self.takeover_trigger = trigger
            self.last_grip_time = now
            self.mode = "human"
            self.emit("manual_ready")
        observation = self.observe(pose)
        sent = time.monotonic()
        if sent - sampled >= self.stale:
            raise RuntimeError("expired manual sample")
        if seq and np.any(delta):
            self.driver.send_gello_delta(delta, sampled - self.last_hand_time, workspace=self.workspace)
        if seq and now - self.last_grip_time >= self.grip_interval:
            self._update_gripper(ticks[6], now)
        self.dispatched(observation, sent, None, seq, stamp)
        self.last_hand_time = sampled
        self.hand_seq = seq

    def _update_gripper(self, ticks: int, now: float) -> None:
        target = trigger_closure(ticks)
        if self.grip == 255 * target:
            return
        if self.grip not in (0, 255):
            # A model can leave a partial setpoint. Keep it until the operator
            # moves the matched trigger deliberately towards the new target.
            travel = trigger_fraction(ticks) - self.takeover_trigger
            if (travel if target else -travel) < 0.03:
                return
        self.driver.send_gripper(target, gello=True)
        self.grip = int(255 * target)
        self.last_grip_time = now
