"""Run the production ROS callbacks and both clients on a clocked in-memory transport."""

# ruff: noqa: SLF001 -- directly exercise callbacks without importing ROS or opening a device.
from contextlib import ExitStack
from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.ur10e_basket import manual_chunk_ur10e as robot
from openpi.rlt.stage2 import env_interface as env

CAPTURE = Path(__file__).resolve().parents[1] / "examples/ur10e_capture"
TICK = 1 / 30


@dataclass
class Servo:
    dt: float = 0.008


class Bus:
    """ROS String messages are serialized by the real publisher/consumer methods."""

    def __init__(self):
        self.now = 100.0
        self.last_pair = -1
        self.pose = np.zeros(6)
        self.dispatch = []
        self.commands = []
        self.events = []
        self.states = []
        self.starts = 0
        self.legacy = False
        self.velocity = np.zeros(6)
        self.driver = Mock(servo=Servo())
        self.driver.downward_guard_status.return_value = {"enabled": False}
        self.driver.commanded_tcp_pose.side_effect = self.pose.copy
        self.driver.send_relative_pose.side_effect = self.send_pose
        self.driver.read_applied_action.return_value = {"gripper_status": {"STA": 3, "FLT": 0, "PRE": 128}}
        self.driver.read_gripper_actual_position.return_value = {"open_positive": 0.0}
        feedback = self.driver._rtde_receive
        feedback.getSafetyMode.return_value = 1
        feedback.getTimestamp.side_effect = self.monotonic
        feedback.getActualTCPPose.side_effect = self.pose.copy
        feedback.getActualTCPSpeed.side_effect = lambda: self.velocity
        feedback.getActualQd.return_value = np.zeros(6)

    def monotonic(self):
        return self.now

    def monotonic_ns(self):
        return round(self.now * 1e9)

    def spin(self, *_, **kwargs):
        self.now += TICK
        if self.node.policy_session:
            self.node.tick_policy()

    def send_pose(self, delta, _rotation):
        self.pose[:3] += delta
        self.dispatch.append(self.now)
        return True

    def reply(self, msg):
        self.events.append(json.loads(msg.data))
        self.on_ack(msg)

    def publish(self, msg):
        command = json.loads(msg.data)
        self.commands.append(command)
        self.node._on_policy_command(msg)
        if command["kind"] == "stop":
            self.spin()

    def request(self, service):
        response = SimpleNamespace(success=False, message="")
        if service.endswith("/start"):
            self.starts += 1
            self.node._start_policy(None, response)
            if self.legacy and response.success:
                meta = json.loads(response.message)
                del meta["rlt_chunk_v1"]
                response.message = json.dumps(meta)
        else:
            assert service.endswith("/state")
            self.node._read_policy_state(None, response)
            self.states.append(response)
        if not response.success:
            raise RuntimeError(response.message)
        return response.message

    def client_node(self, _name):
        node = Mock()
        node.create_publisher.return_value = Mock(publish=self.publish)
        node.create_subscription.side_effect = lambda _, topic, fn, depth: setattr(self, "on_ack", fn)
        node.create_client.side_effect = lambda _, service: service
        return node

    def start(self, **kwargs):
        return robot.PolicyBackendClient(self.stack, **kwargs)

    def raw(self, **fields):
        command = {
            "kind": "execute_rlt",
            "session": self.node.policy_session,
            "seq": 1,
            "capture": self.now,
            "actions": np.zeros((10, 7)).tolist(),
            "steps": 10,
            "lead": 0,
            "workspace": None,
        }
        self.publish(SimpleNamespace(data=json.dumps(command | fields)))

    def latest_pair(self):
        return self.pair(self.last_pair)

    def pair(self, sequence, **kwargs):
        self.last_pair = sequence + 1
        self.now += 0.001
        frame = SimpleNamespace(capture_monotonic_ns=round(self.now * 1e9), bgr=np.zeros((224, 224, 3), np.uint8))
        return SimpleNamespace(pair_sequence=sequence + 1, opst_frame=frame, wrist_frame=frame)

    def backend_env(self):
        return env.BackendChunkEnv(
            self.stack, SimpleNamespace(workspace=None, robot_ip="fake", camera_host="fake", camera_port=0)
        )


@pytest.fixture
def bus(monkeypatch):
    bus = Bus()
    # Substitute all external transport and driver modules before loading the production node.
    monkeypatch.syspath_prepend(str(CAPTURE))
    for name in (
        "teleop_ur10e_rtde.driver",
        "teleop_ur10e_rtde.execution_feedback",
        "teleop_ur10e_rtde.math_utils",
        "teleop_ur10e_rtde.ros2_node",
        "ur_capture.driver",
        "ur_capture.gello_capture",
        "ur_capture.recording_gate",
    ):
        monkeypatch.setitem(sys.modules, name, Mock())

    class Node:
        def __init__(self, *_):
            bus.node = self

        create_subscription = Mock()
        create_service = Mock()
        destroy_node = Mock()
        get_logger = Mock()
        create_publisher = Mock(return_value=SimpleNamespace(publish=bus.reply))

    ros = Mock(create_node=bus.client_node, spin_once=bus.spin)
    ros.ok.return_value = False
    for name, module in {
        "rclpy": ros,
        "rclpy.node": SimpleNamespace(Node=Node),
        "rclpy.duration": SimpleNamespace(Duration=Mock()),
        "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
        "std_msgs.msg": SimpleNamespace(String=SimpleNamespace),
        "std_srvs.srv": SimpleNamespace(Trigger=Mock()),
        "teleoperation.capture.camera_service": SimpleNamespace(
            CameraServiceClient=Mock(return_value=Mock(latest_pair=bus.latest_pair, wait_next_pair=bus.pair))
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("mock_ros_backend", CAPTURE / "ur_capture/ros2_node.py")
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    args = SimpleNamespace(
        speed=0.02,
        max_speed=0.05,
        acceleration=0.1,
        max_acceleration=0.5,
        dt=0.008,
        max_position_delta=0.05,
        max_angular_delta=0.25,
        max_downward_delta=0.32,
        stale_after=0.25,
        training_telemetry_rate=30,
        capture_init_service=None,
        topic="Target_Pose",
        enable_gripper=False,
        training_telemetry_topic=None,
        lookahead_time=0.1,
        gain=300,
        gripper_host="fake",
        gripper_port=0,
        gripper_speed=0.5,
        gripper_force=0.5,
        no_gripper_activate=True,
        robot_ip="fake",
        skip_robot_safety_check=False,
        max_tcp_x=-0.5,
        max_target_step=0.03,
        max_angular_step=0.08,
        max_target_speed=0,
        max_angular_speed=0,
    )
    backend.parse_args = lambda: args
    backend._require_ros2 = lambda: (
        ros,
        SimpleNamespace,
        SimpleNamespace,
        SimpleNamespace,
        SimpleNamespace,
        SimpleNamespace,
    )
    backend.GelloDriver = Mock(return_value=bus.driver)
    backend.time = bus
    backend.main()
    bus.node.capture_init_state = "waiting_for_leader"
    monkeypatch.setattr(robot, "time", bus)
    monkeypatch.setattr(env, "time", bus)
    monkeypatch.setattr(robot.PolicyBackendClient, "_call", lambda self, service: bus.request(service))
    monkeypatch.setattr(robot, "monitor_active_tcp_offset", lambda _: nullcontext(lambda: np.zeros(6)))
    with ExitStack() as bus.stack:
        yield bus


class Inference:
    def __init__(self, count):
        self.count = count
        self.episode = None

    def get_server_metadata(self):
        return {
            "training": True,
            "rtc": False,
            "execution_horizon": self.count,
            "action_horizon": 50,
            "identity": "test",
        }

    def infer(self, obs):
        if "episode" in obs:
            self.episode = obs["episode"]
            return {"transitions": len(self.episode["blocks"])}
        actions = np.tile(obs["state"], (50, 1))
        actions[:, 0] += np.arange(1, 51) * 0.0005
        return {"actions": actions, "mode": "rlt_actor", "decision": {}, "step": 2}


@pytest.mark.parametrize("count", [10, 20])
@pytest.mark.parametrize("key", ["s", "f", "d"])
def test_three_blocks_takeover_resume_and_terminal_frame(bus, count, key):
    client = Inference(count)
    keys = env.KeyboardRewardProvider()
    events = iter([None, " ", " ", key])

    def poll(_):
        assert bus.node.policy_session is not None
        return keys.keys.get(next(events))

    reward = env.CallbackRewardProvider(poll)
    result = env.collect_episode(client, bus.backend_env(), reward, keys.jog)
    assert bus.starts == 1
    assert len(bus.states) == 4
    assert bus.node.capture_init_state == "idle"
    assert bus.node.policy_session is None
    assert len(bus.dispatch) == 3 * count
    np.testing.assert_allclose(np.diff(np.array(bus.dispatch).reshape(3, count)), TICK)
    complete = [e for e in bus.events if e["kind"] == "complete"]
    assert [(e["seq"], e["offset"], e["steps"]) for e in complete] == [(1, 0, count), (2, 0, count), (3, 0, count)]
    assert len({e["session"] for e in complete}) == 1
    assert [m["kind"] for m in bus.commands if m["kind"] != "heartbeat"] == ["execute_rlt"] * 3 + ["stop"]
    if key == "d":
        assert client.episode is None
        assert result["transitions"] == 0
    else:
        assert client.episode["success"] == (key == "s")
        assert [b["source"] for b in client.episode["blocks"]] == ["online", "human", "online"]
        assert client.episode["final"]["state"][0] == pytest.approx(count * 0.001)
        assert all(b["executed"].shape == (count, 7) for b in client.episode["blocks"])


def test_no_legacy_fallback(bus):
    bus.legacy = True
    with pytest.raises(RuntimeError, match="rlt_chunk_v1"):
        bus.backend_env().observe()
    assert [m["kind"] for m in bus.commands] == ["stop"]
    assert not bus.dispatch


def test_idle_timeout_even_with_heartbeat(bus):
    client = bus.start()
    client.submit_rlt(np.zeros((10, 7)), bus.now, 10, None)
    for _ in range(20):
        event = client.poll()
        if event and event["kind"] == "complete":
            break
    assert event["kind"] == "complete"
    assert client.state()[0].shape == (7,)
    bus.now += 3.01
    bus.raw(kind="heartbeat")
    bus.spin()
    assert bus.node.policy_session is None
    assert bus.node.capture_init_state == "idle"
    with pytest.raises(RuntimeError, match=r"init\.sh"):
        bus.start()


@pytest.mark.parametrize(
    "bad",
    [
        {"steps": 15, "actions": np.zeros((15, 7)).tolist()},
        {"actions": np.zeros((50, 7)).tolist()},
        {"actions": np.full((10, 7), np.nan).tolist()},
        {"lead": 1},
        {"lead": False},
        {"seq": 2},
        {"adaptive_handoff": True},
        {"handoff_delay": 2},
        {"final": True},
        {"capture": 0},
        {"workspace": [[0, 0]] * 3},
    ],
)
def test_invalid_wire_blocks(bus, bad):
    bus.start()
    bus.raw(**bad)
    assert bus.events[-1]["kind"] == "error"
    bus.spin()
    assert bus.node.policy_session is None
    assert not bus.dispatch


@pytest.mark.parametrize("legacy_first", [False, True])
def test_no_mixed_protocol_or_queue(bus, legacy_first):
    client = bus.start()
    a = np.zeros((50, 7))
    if legacy_first:
        client.submit(a, bus.now, bus.now, 10, 2, None)
        bus.raw(seq=2)
    else:
        client.submit_rlt(a[:10], bus.now, 10, None)
        client.submit(a, bus.now, bus.now, 10, 2, None)
    assert bus.events[-1]["kind"] == "error"
    assert bus.node.policy_next is None
    bus.spin()
    assert not bus.dispatch


@pytest.mark.parametrize(("field", "value"), [("seq", 2), ("steps", 9), ("offset", 1), ("session", "wrong")])
def test_bad_complete_not_recorded(bus, field, value):
    backend = bus.backend_env()
    backend.observe()
    poll = backend.driver.poll

    def corrupt():
        event = poll()
        if event and event["kind"] == "complete":
            event[field] = value
        return event

    backend.driver.poll = corrupt
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        backend.execute(np.zeros((10, 7)), lambda: None)


def test_legacy_short_block_rejected(bus):
    client = bus.start()
    client.submit(np.zeros((10, 7)), bus.now, bus.now, 10, 0, None, final=True)
    assert "Invalid policy action horizon" in bus.events[-1]["error"]
    bus.spin()
    assert not bus.dispatch


@pytest.mark.parametrize("adaptive", [False, True], ids=["rtc_v1", "rtc_v2"])
def test_legacy_rtc_prefetch_and_final(bus, adaptive):
    client = bus.start(rtc=True)
    actions = np.zeros((50, 7))
    max_steps = 20 if adaptive else None
    client.submit(actions, bus.now, bus.now, 10, 2, None, adaptive_handoff=adaptive, max_steps=max_steps)
    for _ in range(20):
        event = client.poll()
        if event and event["kind"] == "prefetch":
            break
    assert event["inference_delay"] == 2
    assert len(event["previous_actions"]) == (2 if adaptive else 40)
    bus.spin()
    client.submit(
        actions,
        event["capture"],
        event["capture"],
        10,
        2 if adaptive else 0,
        None,
        handoff_delay=2,
        final=not adaptive,
        adaptive_handoff=adaptive,
        max_steps=max_steps,
    )
    for _ in range(20):
        if bus.node.policy_session is None:
            break
        client.poll()
    started = [e for e in bus.events if e["kind"] == "started"]
    assert [e["offset"] for e in started] == [0, 2]
    assert [e["steps"] for e in bus.events if e["kind"] == "complete"] == [10, 10]
    assert len(bus.dispatch) == 20
    assert bus.node.capture_init_state == "idle"
    with pytest.raises(RuntimeError, match=r"init\.sh"):
        bus.start()


def test_pending_label_drops_prediction_not_session(bus):
    client = Inference(10)
    reward = env.CallbackRewardProvider(lambda _: None)

    def interrupt():
        if len(bus.states) == 2 and bus.node.policy_block is None:
            return "success"
        return None

    reward.poll_interrupt = interrupt
    assert env.collect_episode(client, bus.backend_env(), reward) == {"transitions": 1}
    assert bus.starts == 1
    assert len(bus.states) == 3
    assert len(bus.dispatch) == 10
    assert bus.node.policy_session is None


def test_no_precompletion_observation(bus):
    backend = bus.backend_env()
    backend.observe()
    backend.execute(np.zeros((10, 7)), lambda: None)
    before = bus.now - 0.01
    bus.raw(seq=2, capture=before)
    assert "pre-completion" in bus.events[-1]["error"]
    bus.spin()
    assert bus.node.policy_session is None


def test_cannot_change_c_between_blocks(bus):
    backend = bus.backend_env()
    backend.observe()
    backend.execute(np.zeros((10, 7)), lambda: None)
    bus.raw(seq=2, steps=20, actions=np.zeros((20, 7)).tolist())
    assert "fixed RLT length" in bus.events[-1]["error"]
    bus.spin()
    assert bus.node.policy_session is None


def test_reject_queued_rlt(bus):
    bus.start()
    bus.raw()
    bus.raw(seq=2)
    assert "queued" in bus.events[-1]["error"]
    bus.spin()
    assert not bus.dispatch


@pytest.mark.parametrize("fault", ["lost_heartbeat", "invalid_speed", "still_moving", "tracking", "step", "stop"])
def test_safety_fault_never_completes(bus, fault):
    client = bus.start()
    actions = np.zeros((10, 7))
    if fault == "tracking":
        bus.driver._rtde_receive.getActualTCPPose.side_effect = lambda: np.ones(6)
    if fault == "step":
        actions[0, 0] = 0.035
    if fault == "invalid_speed":
        bus.velocity[0] = np.nan
    if fault == "still_moving":
        bus.velocity[0] = 0.01
    client.submit_rlt(actions, bus.now, 10, None)
    if fault == "lost_heartbeat":
        bus.now += 0.26
        bus.spin()
        assert "heartbeat" in bus.events[-1]["error"]
    elif fault == "stop":
        client.poll()
        client.stop()
    else:
        for _ in range(90):
            client.poll()
            if bus.node.policy_session is None:
                break
        assert bus.events[-1]["kind"] == "error"
    assert not any(e["kind"] == "complete" for e in bus.events)
    assert bus.node.policy_session is None
    assert bus.driver.servo.dt == 0.008
    assert bus.driver.stop_servo.call_count >= 2


def test_legacy_final_keeps_original_50_to_10_contract(bus):
    client = bus.start()
    client.submit(np.zeros((50, 7)), bus.now, bus.now, 10, 0, None, final=True)
    for _ in range(15):
        client.poll()
        if bus.node.policy_session is None:
            break
    assert len(bus.dispatch) == 10
    assert [e["kind"] for e in bus.events] == ["started", "complete"]
    assert bus.events[-1]["steps"] == 10
    assert "offset" not in bus.events[-1]
    assert bus.node.capture_init_state == "idle"


def test_first_pair_starts_at_live_edge(bus):
    arm = bus.backend_env()
    bus.last_pair = 59
    arm.camera.wait_next_pair = Mock(side_effect=AssertionError("buffer backlog was read"))
    arm.observe()
    assert arm.sequence == 60


def test_cached_pair_before_ack_waits_for_both_cameras(bus):
    arm = bus.backend_env()
    arm.observe()
    cached = bus.latest_pair()
    bus.now += 0.05
    arm.completed_at = bus.now
    cached.opst_frame = SimpleNamespace(capture_monotonic_ns=bus.monotonic_ns(), bgr=cached.wrist_frame.bgr)
    arm.camera.latest_pair = lambda: cached
    arm.observe()
    assert arm.sequence == cached.pair_sequence + 1
    assert arm.capture >= arm.completed_at


def test_rtc_replaces_stale_pair_without_changing_feedback_time(bus):
    arm = bus.backend_env()
    stale = bus.latest_pair()
    bus.now += 0.31
    arm.camera.latest_pair = lambda: stale
    stamp = bus.now
    arm.observe(prefetch={"state": np.zeros(7), "capture": stamp})
    assert arm.capture == stamp
    assert arm.sequence == stale.pair_sequence + 1
    assert bus.now - stamp < TICK


@pytest.mark.parametrize("camera", ["opst", "wrist"])
def test_rtc_frozen_camera_stops_and_does_not_train(bus, monkeypatch, camera):
    def latest():
        pair = bus.latest_pair()
        if bus.dispatch:
            setattr(pair, camera + "_frame", SimpleNamespace(capture_monotonic_ns=bus.monotonic_ns() - 300_000_000))
        return pair

    def stalled_frame(previous, timeout_sec):
        assert 0 < timeout_sec <= TICK + 1e-9
        raise TimeoutError

    from teleoperation.capture.camera_service import CameraServiceClient

    camera_client = CameraServiceClient.return_value
    camera_client.latest_pair = latest
    camera_client.wait_next_pair = stalled_frame
    with pytest.raises(env.ObservationTimeout, match=r"opst=.*wrist=.*state="):
        run_training(bus, monkeypatch, [])
    assert bus.node.policy_session is None
    assert bus.client.episode is None
    assert len(bus.dispatch) < 10


def test_stale_camera_still_aborts(bus):
    arm = bus.backend_env()
    stale = bus.latest_pair()
    bus.now += 0.5
    arm.camera.latest_pair = lambda: stale
    with pytest.raises(RuntimeError, match="stale observation"):
        arm.observe()
    assert not bus.dispatch


class RTCInference(Inference):
    def get_server_metadata(self):
        return dict(super().get_server_metadata(), rtc=True, rtc_mode="v2", rlt_rtc_lead=6)

    def infer(self, request):
        if "episode" in request or "checkpoint" in request:
            return super().infer(request) if "episode" in request else {}
        result = super().infer(request)
        if request.get("prefix_delay"):
            assert request["prefix_delay"] == 6
            np.testing.assert_allclose(request["prefix_actions"], result["actions"][:6], atol=1e-6)
        return result


def run_training(bus, monkeypatch, events, *, count=10, limit=60, client=None):
    from concurrent.futures import Future

    from openpi.rlt.stage2 import rtc_rollout

    class ClockedWorker:
        def submit(self, fn, obs):
            f = Future()
            f.set_result(fn(obs))
            return f

    def interrupt():
        if events and len(bus.dispatch) >= events[0][0]:
            return events.pop(0)[1]
        return None

    monkeypatch.setattr(rtc_rollout, "ThreadPoolExecutor", lambda **kw: nullcontext(ClockedWorker()))
    monkeypatch.setattr(rtc_rollout, "time", bus)
    keys = env.CallbackRewardProvider(lambda obs: None)
    keys.poll_interrupt = interrupt
    bus.client = client or RTCInference(count)
    backend = bus.backend_env()
    return env.collect_episode(bus.client, backend, keys, env.KeyboardIntervention(), train_rtc=True, max_steps=limit)


@pytest.mark.parametrize("count", [10, 20])
def test_rtc_training_continuous_and_aligned(bus, monkeypatch, count):
    assert run_training(bus, monkeypatch, [(2 * count + 1, "success")], count=count) == {"transitions": 3}
    blocks = bus.client.episode["blocks"]
    assert [b["offset"] for b in blocks] == [0, 6, 6]
    np.testing.assert_allclose(
        np.concatenate([b["executed"] for b in blocks])[:, 0], np.arange(1, count * 3 + 1) * 0.0005, atol=1e-6
    )
    assert len(bus.dispatch) == 3 * count
    assert np.max(np.diff(bus.dispatch)) < TICK + 0.002
    assert [e["settled"] for e in bus.events if e["kind"] == "complete"] == [False, False, True]
    assert bus.node.policy_session is None


@pytest.mark.parametrize("when", [2, 6, 7, 12, 16, 20, 26])
def test_rtc_training_cancel_unstarted(bus, monkeypatch, when):
    run_training(bus, monkeypatch, [(when, "failure")])
    assert not bus.client.episode["success"]
    assert len(bus.client.episode["blocks"]) == (when + 9) // 10
    assert len(bus.dispatch) == ((when + 9) // 10) * 10
    assert bus.node.policy_session is None


def test_rtc_training_manual_boundary(bus, monkeypatch):
    run_training(bus, monkeypatch, [(7, "intervene"), (13, "intervene"), (23, "success")])
    blocks = bus.client.episode["blocks"]
    assert [b["source"] for b in blocks] == ["online", "human", "online"]
    assert [b.get("offset", 0) for b in blocks] == [0, 0, 0]
    assert len(bus.dispatch) == 30


@pytest.mark.parametrize("key", ["discard", "stop", None])
def test_rtc_training_unlabelled_dropped(bus, monkeypatch, key):
    if key == "stop":
        with pytest.raises(KeyboardInterrupt):
            run_training(bus, monkeypatch, [(4, key)])
    else:
        assert run_training(bus, monkeypatch, [(4, key)], limit=20) == {"transitions": 0}
    assert len(bus.dispatch) == (4 if key else 20)
    assert bus.client.episode is None
    assert bus.node.policy_session is None


@pytest.mark.parametrize("fault", ["prefix", "ack", "stale", "late", "last_target", "missing_target"])
def test_rtc_training_bad_handoff(bus, monkeypatch, fault):
    ack = robot.PolicyBackendClient._on_ack

    def corrupt(self, msg):
        e = json.loads(msg.data)
        if e["kind"] == "prefetch":
            if fault == "last_target":
                e["last_target"][0] += 0.01
            if fault == "missing_target":
                del e["last_target"]
            if fault == "prefix":
                e["previous_actions"][0][0] += 0.01
            if fault == "stale":
                e["capture"] -= 1
            if fault == "late":
                bus.now += 0.22
        if e["kind"] == "complete" and fault == "ack":
            e["offset"] += 1
        ack(self, SimpleNamespace(data=json.dumps(e)))

    monkeypatch.setattr(robot.PolicyBackendClient, "_on_ack", corrupt)
    with pytest.raises(RuntimeError):
        run_training(bus, monkeypatch, [(25, "success")])
    assert bus.client.episode is None
    assert bus.node.policy_session is None


def test_rtc_guard_abort_stops_without_episode(bus, monkeypatch):
    from openpi.rlt.stage2.safety import SafetyAbortError

    class Rejected(RTCInference):
        def infer(self, request):
            if request.get("prefix_delay"):
                assert request["rtc_rollout"]
                np.testing.assert_allclose(request["rtc_last_command"][:6], bus.events[-1]["last_target"])
                return {"rtc_abort": "tracking translation"}
            return super().infer(request)

    with pytest.raises(SafetyAbortError, match="tracking translation"):
        run_training(bus, monkeypatch, [], client=Rejected(10))
    assert bus.node.policy_session is None
    assert bus.client.episode is None
    assert len(bus.dispatch) < 10
