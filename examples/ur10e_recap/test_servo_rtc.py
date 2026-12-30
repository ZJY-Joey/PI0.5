"""Offline dual-rate scheduling, real backend callbacks and in-memory controller feedback."""

# ruff: noqa: SLF001, PT027  # Invoke actual ROS callbacks without binding a transport.
import importlib.util
import json
import math
import time
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from ur_capture.servo_rtc import CbrRTC
from ur_capture.servo_rtc import ServoRTC
from ur_capture.servo_rtc import blend_handoff
from ur_capture.servo_rtc import interpolate

from examples.ur10e_recap import test_backend


def stationary():
    return np.tile([0.0] * 6 + [1.0], (50, 1))


class ServoTest(unittest.TestCase):
    def test_short_rotation_and_grip(self):
        data = stationary()
        start = data[0].copy()
        start[5] = math.radians(179)
        data[0, [0, 5, 6]] = [0.01, math.radians(-179), -1]
        result = interpolate(start, data)
        np.testing.assert_allclose(result[0, [0, 6]], [0.005, 1])
        np.testing.assert_allclose(Rotation.from_rotvec(result[0, 3:6]).magnitude(), math.pi)
        np.testing.assert_array_equal(result[1::2], data)

    def test_blend_short_arc_and_gripper(self):
        old = stationary()
        old[:, 5] = math.radians(179)
        incoming = stationary()
        incoming[:, [0, 5, 6]] = [0.004, math.radians(-179), -1]
        original = incoming.copy()
        blend_handoff(old, incoming)
        np.testing.assert_allclose(incoming[:2, 0], [0.001, 0.003])
        np.testing.assert_allclose(np.degrees(incoming[:2, 5]), [179.5, -179.5])
        np.testing.assert_array_equal(incoming[:, 6], original[:, 6])
        np.testing.assert_array_equal(incoming[2:], original[2:])

    def test_cadence_and_committed_prefix(self):
        data = stationary()
        data[:, 0] = np.arange(50)
        plan = ServoRTC(data[0], data, 0, 600)
        requests = []
        boundaries = []
        phase = None
        for tick in range(1200):
            if plan.pending and tick == plan.pending[0] + 8:
                _, sent, lead = plan.pending
                left = lead - 8
                previous = plan.plan.copy()
                plan.accept(len(requests) + 1, data, sent, sent, sent + 0.13)
                np.testing.assert_array_equal(plan.plan[:left], previous[:left])
                expected = 0.25 * previous[left + 1] + 0.75 * data[5]
                np.testing.assert_allclose(plan.plan[left + 1], expected)
                np.testing.assert_array_equal(plan.plan[left + 3], data[6])
            if phase != plan.active.seq:
                phase = plan.active.seq
                boundaries.append(tick)
            prefix = plan.request(tick / 60)
            if prefix is not None:
                requests.append(tick)
                assert prefix.shape == (5, 7)
                np.testing.assert_array_equal(prefix[-1], plan.plan[plan.lead - 1])
            plan.advance()
        assert plan.finished
        assert boundaries[:2] == [0, 12]
        assert set(np.diff(requests)) == {8, 9}
        assert len(requests) == 139
        assert plan.lead == 9

    def test_one_tick_overrun_and_deadline(self):
        data = stationary()
        data[:, 0] = np.arange(50)
        plan = ServoRTC(data[0], data, 0, None)
        plan.lead = 9
        for tick in range(12):
            plan.request(tick / 60)
            plan.advance()
        sent = plan.pending[1]
        old = plan.plan[0].copy()
        plan.accept(2, data, sent, sent, sent + 0.158)
        assert plan.active.seq == 2
        assert plan.lead == 10
        np.testing.assert_allclose(plan.plan[0], 0.75 * old + 0.25 * data[5])
        plan.request(0.2)
        with self.assertRaises(TimeoutError):
            plan.request(0.37)
        with self.assertRaises(TimeoutError):
            plan.accept(3, data, 0.2, 0.2, 0.37)

    def test_short_trial_does_not_prefetch(self):
        data = stationary()
        plan = ServoRTC(data[0], data, 0, 6)
        for i in range(12):
            assert plan.request(i / 60) is None
            plan.advance()
        assert plan.finished


requires_cbr = unittest.skipUnless(importlib.util.find_spec("ur10e_pi05_rtc"), "Requires the original CBR queue")


@requires_cbr
class CbrQueueTest(unittest.TestCase):
    def test_adaptive_prefix_and_handoff(self):
        data = stationary()
        data[:, 0] = np.arange(50) * 0.0001
        plan = CbrRTC(data[0], data, 0, 60)
        boundaries = []
        requests = []
        for tick in range(60):
            if plan.pending and tick == plan.pending[0] + 4:
                anchor = plan.pending[1]
                plan.accept(len(requests) + 1, data, anchor, anchor, tick / 30)
            prefix = plan.request(tick / 30)
            if prefix is not None:
                requests.append((tick, len(prefix)))
                np.testing.assert_allclose(prefix[0, 0], data[11 if tick == 11 else 14, 0])
            _, index = plan.next_target()
            if tick == plan.active.start:
                boundaries.append((tick, index))
            plan.advance()
        assert plan.finished
        assert requests == [(11, 4), (25, 5), (39, 5), (53, 5)]
        assert boundaries == [(0, 0), (15, 4), (29, 4), (43, 4), (57, 4)]

    def test_response_after_ten_60hz_ticks(self):
        data = stationary()
        plan = CbrRTC(data[0], data, 0, None)
        for tick in range(18):
            plan.request(tick / 30)
            plan.next_target()
            plan.advance()
        anchor = plan.pending[1]
        assert plan.request(anchor + 0.24) is None
        plan.accept(2, data, anchor, anchor, anchor + 0.249)
        assert plan.active.seq == 2
        assert plan.active.elapsed == 7

    def test_gripper_and_timeout(self):
        data = stationary()
        plan = CbrRTC(data[0], data, 0, None)
        assert plan.grip_due(0.04, 0.0)
        assert not plan.grip_due(0.0, 0.05)
        assert not plan.grip_due(0.06, 0.12)
        assert plan.grip_due(0.0, 0.13)
        for tick in range(12):
            plan.request(tick / 30)
            plan.next_target()
            plan.advance()
        anchor = plan.pending[1]
        with self.assertRaises(TimeoutError):
            plan.request(anchor + 0.25)
        with self.assertRaises(TimeoutError):
            plan.accept(2, data, anchor, anchor, anchor + 0.25)


class TimedBackendTest(test_backend.BackendTest):
    native = False

    def exercise(self, node, **kw):
        node.capture_init_state = "waiting_for_leader"
        response = node._start_recap(None, SimpleNamespace(success=False))
        metadata = json.loads(response.message)
        assert metadata["cbr_queue" if self.native else "rtc_servo_60hz"]
        ticks = 12 if self.native else 3
        confirmed = ticks - 1 if self.native else ticks // 2

        def send(kind, **fields):
            data = {"session": metadata["session"], "kind": kind, **fields}
            node._on_policy_command(SimpleNamespace(data=json.dumps(data)))

        start = time.monotonic()
        command = {
            "seq": 1,
            "capture": start,
            "anchor": start,
            "lead": 4 if self.native else 5,
            "steps": 15 if self.native else 6,
            "cbr_queue": self.native,
            "max_steps": 900,
            "workspace": None,
            "adaptive_handoff": True,
            "actions": stationary().tolist(),
            "control_hz": 30 if self.native else 60,
        }
        original_gain = self.driver.servo.gain
        send("execute", **command)
        assert self.driver.servo.dt == 1 / command["control_hz"]
        assert self.driver.servo.gain == 250
        for _ in range(ticks):
            send("heartbeat")
            time.sleep(max(0, node.policy_due - time.monotonic()))
            node.tick_policy()
        assert self.driver.send_relative_pose.call_count == ticks
        assert node.recap.count == confirmed
        assert node.timed.pending is not None
        send("hold")
        # A pending 30 Hz waypoint has no pre-stop feedback and must never be relabeled.
        assert node.recap.dropped == int(self.native)
        assert node.timed is None
        assert node.policy_prefetch is None
        assert node.policy_block is None
        assert self.driver.servo.dt == 1 / 30
        assert self.driver.servo.gain == original_gain
        send("execute", **{**command, "seq": 2})
        node.tick_policy()
        assert node.recap.mode == "hold"
        send("manual", hand_seq=0, ticks=[100] * 6 + [2305], sample_ns=time.monotonic_ns(), confirmed=True)
        time.sleep(0.012)
        node.tick_policy()
        assert node.recap.mode == "human"
        assert node.recap.count == confirmed + 1
        send("stop")
        node.tick_policy()
        assert self.driver.send_relative_pose.call_count == ticks
        assert self.driver.servo.dt == 0.002
        assert self.driver.servo.gain == original_gain
        assert node.policy_session is None
        self.finished = True
        raise KeyboardInterrupt


@requires_cbr
class CbrBackendTest(TimedBackendTest):
    native = True


class CbrStartTest(test_backend.BackendTest):
    def exercise(self, node, **kw):
        node.capture_init_state = "waiting_for_leader"
        response = node._start_recap(None, SimpleNamespace(success=False))
        start = time.monotonic()
        actions = stationary()
        actions[0, 0] = 0.1
        command = {
            "kind": "execute",
            "session": json.loads(response.message)["session"],
            "seq": 1,
            "capture": start,
            "anchor": start,
            "lead": 4,
            "steps": 15,
            "max_steps": 1800,
            "adaptive_handoff": True,
            "actions": actions.tolist(),
            "control_hz": 30,
            "cbr_queue": True,
        }
        node._on_policy_command(SimpleNamespace(data=json.dumps(command)))
        assert node.policy_stop
        assert "motion envelope" in json.loads(node.policy_ack.publish.call_args.args[0].data)["error"]
        node.tick_policy()
        self.driver.send_relative_pose.assert_not_called()
        self.finished = True
        raise KeyboardInterrupt
