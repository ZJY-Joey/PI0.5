"""CPU gates and read-only network tests. No ROS, cameras or GPU required."""

# ruff: noqa: E402 -- hide accelerators before importing torch.
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ.setdefault("OMP_NUM_THREADS", "2")
PATHS = [str(ROOT / p) for p in ("src", "scripts", "packages/openpi-client/src", ".")]
sys.path[:0] = PATHS

from collections import Counter
from contextlib import contextmanager
import json
import shutil
import subprocess
import threading
import time
import urllib.request

import numpy as np
import pytest
import rlt_stage2_verify_mock as mock
from openpi.rlt.stage2.config import SafetyConfig
import torch
from websockets.sync.client import connect

from openpi.rlt.stage2 import viz_server as viz
from openpi.rlt.stage2.env_interface import CallbackRewardProvider
from openpi.rlt.stage2.env_interface import MockUR10eChunkEnv
from openpi.rlt.stage2.env_interface import collect_episode
from openpi.rlt.stage2.policy_wrapper import RLTStage2Policy


@pytest.fixture(scope="module")
def gates():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(PATHS))
    output = subprocess.run(
        [sys.executable, str(ROOT / "scripts/rlt_stage2_verify_mock.py")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    print(output.stdout)
    return json.loads(output.stdout.splitlines()[-1])


@pytest.mark.parametrize("gate", [f"G{i}" for i in range(1, 9)])
def test_original_gates(gates, gate):
    assert gates["device"] == "cpu"
    assert gates["passed"] == 8
    assert gate in gates["gates"]


def test_no_cdn():
    html = viz.HTML.read_text()
    assert "http://" not in html
    assert "https://" not in html
    assert "script src" not in html
    assert "stylesheet" not in html
    assert sum(p.stat().st_size for p in viz.HTML.parent.rglob("*") if p.is_file()) < 250_000
    for path in viz.HTML.parent.rglob("*.js"):
        assert "http://" not in path.read_text()
        assert "https://" not in path.read_text()


def test_dashboard_geometry():
    """Run the shipped JS model without a display, robot, or an external asset directory."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to evaluate the inline model")
    html = viz.HTML.read_text()
    model = html[html.index("const add =") : html.index("function surface(")]
    js = (
        """
    const document = {createElement: () => ({getContext: () => null})};
    """
        + model
        + """
    const q = fk([0.3, -1.25, 1.3, -1.6, -1.4, 0.5]);
    function gap(value) {
      const pads = [];
      gripper(() => {}, (p, u, v, w, color) => {
        if (color === rubber) pads.push([p[0] - norm(u), p[0] + norm(u)]);
      }, O, X, Z, value);
      return pads[1][0] - pads[0][1];
    }
    const links = [];
    robot({
      lathe(p, axis, profile) {
        if (profile.at(-1)[0] > 500) links.push(p);
      }, block() {}, finish() {}
    }, q, 1, true);
    const pose = visual([0.58, -0.12, 0.26, 3.08, 0.04, 0.12], false);
    console.log(JSON.stringify({
      q, links, gaps: [gap(1), gap(0)], end: pose.points[6],
      lengths: pose.points.slice(1).map((p,i) => norm(sub(p, pose.points[i])))
    }));
    """
    )
    result = subprocess.run([node], input=js, text=True, capture_output=True, timeout=10, check=True)
    data = json.loads(result.stdout)
    # Independent station/manifests/chain.json product of a @ Rz(q) @ b, in the robot base frame.
    q = data["q"]
    np.testing.assert_allclose(q["points"][-1], [-0.78478092, -0.44578879, 0.61625568], atol=1e-7)
    np.testing.assert_allclose(q["x"], [0.20530703, 0.96875382, -0.13915838], atol=1e-7)
    np.testing.assert_allclose(q["z"], [0.06980573, -0.15631994, -0.98523664], atol=1e-7)
    offsets = np.array(data["links"]) - q["points"][1:3]
    np.testing.assert_allclose(offsets, np.outer([0.17, 0.04], q["side"]), atol=1e-8)
    np.testing.assert_allclose(data["gaps"], [0.0835, 0], atol=1e-5)
    np.testing.assert_allclose(data["lengths"], [0.1807, 0.6127, 0.57155, 0.17415, 0.11985, 0.11655])
    np.testing.assert_allclose(data["end"], [0.58, -0.12, 0.26])


@contextmanager
def cli(*args):
    p = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/rlt_stage2_viz_replay.py"), "--port", "0", *args],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = p.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:")
        yield url
    finally:
        p.terminate()
        p.wait(timeout=5)


def read(ws, until):
    events = []
    while True:
        e = json.loads(ws.recv(timeout=10))
        events.append(e)
        if until(e):
            return events


def check(url, until):
    with urllib.request.urlopen(url, timeout=4) as response:
        assert response.status == 200
        assert response.headers.get_content_type() == "text/html"
        assert response.read() == viz.HTML.read_bytes()
    with connect(url.replace("http:", "ws:") + "ws", origin=url.rstrip("/")) as ws:
        events = read(ws, until)
    print(url, "HTTP 200", Counter(e["type"] for e in events))
    for kind, fields in {
        "step": "state a_vla a_raw a_exec delta mm deg guard before after",
        "episode": "episode intervention success rolling",
        "update": "step q1 q2 target_q critic1 critic2 actor_loss bc_loss",
        "probe_diff": "delta_prev delta_new q_prev q_new q_change prev new",
        "leaderboard": "best rows",
    }.items():
        subset = [e for e in events if e["type"] == kind]
        assert subset
        assert all(set(fields.split()) <= e.keys() for e in subset)
    assert any(e["type"] == "update" and e["bc_loss"] is not None for e in events)
    return events


def test_demo_and_replay(tmp_path):
    log = tmp_path / "viz_telemetry.jsonl"
    with cli("--demo", "--save", log) as url:
        demo = check(url, lambda e: e["type"] == "ready")
    with log.open("ab") as out:
        out.write(b'{"type":"unfinished')
    with cli(log) as url:
        replay = check(url, lambda e: e["type"] == "ready")
    assert demo[1:] == replay[1:]
    assert demo[-2]["best"] == "v3"
    assert len(demo[-2]["rows"]) == 5
    clipped = next(e for e in demo if e.get("guard"))
    assert clipped["limits"] == [SafetyConfig().max_step_m * 1000, SafetyConfig().max_step_rad]
    assert clipped["before"][0] > clipped["limits"][0] >= clipped["after"][0]
    assert clipped["a_exec"] == clipped["a_vla"] != clipped["a_raw"]


def test_live_training(tmp_path):
    torch.set_num_threads(2)
    log = tmp_path / "viz_telemetry.jsonl"
    runtime = mock.MockVLA()
    learner = mock.make_learner(tmp_path)
    server = viz.VizServer(port=0, log=log).start()
    try:
        monitor = viz.Monitor(
            server, runtime, mock.SMALL, tmp_path, ["python", "scripts/rlt_stage2_actor.py", "--mode", "serve"]
        )
        learner.monitor = monitor
        learner.viz_export = True
        learner.archive_version()
        policy = RLTStage2Policy(
            runtime,
            mock.SMALL,
            learner=learner,
            journal=learner.journal,
            auto=True,
            actor_path=tmp_path / "actor_latest.pt",
            monitor=monitor,
        )
        with mock.websocket(policy) as client:
            for outcome in ("failure", "success"):
                env = MockUR10eChunkEnv()
                result = collect_episode(
                    client,
                    env,
                    CallbackRewardProvider(lambda obs, outcome=outcome: outcome if obs["state"][0] > 0.006 else None),
                )
                assert result["transitions"] == 1
            client.infer(dict(env.observe(), joints=np.zeros(6)))
        events = check(
            f"http://127.0.0.1:{server.port}/",
            lambda e: (
                e["type"] == "leaderboard"
                and len(e["rows"]) == 3
                and any(r["path"] and r["update_step"] == 10 for r in e["rows"])
            ),
        )
    finally:
        server.close()
    events = list(viz.read_events(log))
    probes = [e for e in events if e["type"] == "probe_diff"]
    assert [e["update_step"] for e in probes] == [0, 5, 10]
    assert probes[0]["new"] == probes[1]["prev"]
    assert probes[1]["new"] == probes[2]["prev"]
    assert probes[1]["q_prev"] != probes[1]["q_new"]
    assert not np.array_equal(probes[1]["delta_prev"], probes[1]["delta_new"])
    assert probes[2]["new"]["state"] == probes[0]["new"]["state"]
    assert sum(e["type"] == "update" for e in events) == 10
    assert any(e.get("joints") == [0] * 6 for e in events)
    board = json.loads(list(viz.playback(events))[-1])
    assert board["best"] == "v1"
    top = board["rows"][0]
    assert top["path"] in top["command"]
    assert top["success_rate"] == 1
    policy.actor_path = Path(top["path"])
    assert policy.reload()
    assert policy.step == 5
    with cli(log) as url:
        check(url, lambda e: e["type"] == "ready")


def test_slow_and_disconnected():
    server = viz.VizServer(port=0, capacity=32).start()
    release = threading.Event()
    entered = threading.Event()

    def stalled():
        entered.set()
        release.wait(5)
        return []

    try:
        address = f"ws://127.0.0.1:{server.port}/ws"
        with connect(address, max_queue=1, close_timeout=0.3):
            with connect(address):
                pass
            server.publish(stalled)
            assert entered.wait(2)
            timings = []
            chunk = viz.motion(np.zeros(7), *[np.zeros((10, 7))] * 3)
            for i in range(20000):
                start = time.perf_counter_ns()
                server.publish_step(update_step=0, frame=i, **chunk)
                timings.append((time.perf_counter_ns() - start) / 1e6)
            assert len(server.pending) == 32
            assert server.pending[0]["frame"] == 19968
            print("publish_step ms p50/p99/max", np.percentile(timings, [50, 99, 100]), "dropped", server.dropped)
            assert np.percentile(timings, 99.9) < 1
            release.set()
    finally:
        release.set()
        server.close()
    assert server.error is None
    assert server.board.rows[0]["counts"]["mm"] == 32


def test_ranking():
    board = viz.Leaderboard()
    for step, q, clip, spread in [
        (0, 2, False, 0.5),
        (1, 3, True, 0.2),
        (2, 3, False, 0.3),
        (3, 3, False, 0.1),
        (4, 9, False, 0),
    ]:
        board.add({"type": "version", "update_step": step, "path": str(step)})
        board.add({"type": "episode", "update_step": step, "success": True, "intervention": step == 4})
        board.add({"type": "step", "update_step": step, "guard": clip, "mm": 0, "deg": 0})
        for c in [1 - spread, 1 + spread]:
            board.add({"type": "update", "update_step": step, "critic1": c, "critic2": c, "q1": q, "q2": q})
    result = board.snapshot()
    assert result["best"] == "v3"
    assert [r["update_step"] for r in result["rows"]] == [3, 2, 1, 0, 4]


def test_async_export_resume_and_partial_log(tmp_path):
    """Separate learner has no Monitor. Its persisted update events drive the UI."""
    runtime = mock.MockVLA()
    learner = mock.make_learner(tmp_path)
    learner.viz_export = True
    learner.archive_version()
    log = tmp_path / "viz_telemetry.jsonl"
    for step in (0, 5):
        server = viz.VizServer(port=0, log=log).start()
        try:
            monitor = viz.Monitor(server, runtime, mock.SMALL, tmp_path, ["python", "scripts/rlt_stage2_actor.py"])
            policy = RLTStage2Policy(
                runtime,
                mock.SMALL,
                journal=learner.journal,
                auto=True,
                actor_path=tmp_path / "actor_latest.pt",
                monitor=monitor,
            )
            obs = dict(MockUR10eChunkEnv().observe(), record=True)
            obs["state"][1] = step * 0.01
            assert policy.predict(obs)["step"] == step
        finally:
            server.close()
        if not step:
            with log.open("ab") as out:
                out.write(b'{"type":"partial')
            learner.journal.append(mock.rows(mock.SMALL, 1, "online"))
            learner.sync()
    events = list(viz.read_events(log))
    assert len([e for e in events if e["type"] == "update"]) == 5
    first, second = [e for e in events if e["type"] == "probe_diff"]
    assert first["new"] == second["prev"]
    assert second["new"]["state"] == first["new"]["state"]
    assert server.error is None


def test_telemetry_failure_isolated(tmp_path):
    class Broken:
        def observe(self, *args):
            raise OSError("disk full")

    runtime = mock.MockVLA()
    policy = RLTStage2Policy(runtime, mock.SMALL, monitor=Broken())
    obs = MockUR10eChunkEnv().observe()
    with_viz = policy.predict(obs)
    policy.monitor = None
    np.testing.assert_array_equal(with_viz["actions"], policy.predict(obs)["actions"])
    server = viz.VizServer(port=0, log=tmp_path).start()
    try:
        with pytest.raises(OSError, match="address already in use"):
            viz.VizServer(port=server.port).start()
        server.publish_step(update_step=0, **viz.motion(np.zeros(7), *[np.zeros((10, 7))] * 3))
    finally:
        server.close()
    assert server.error is None
    assert len(server.history) == 1


def test_probe_does_not_consume_training_rng(tmp_path):
    runtime = mock.MockVLA()
    learner = mock.make_learner(tmp_path)
    server = viz.VizServer(port=0).start()
    monitor = viz.Monitor(server, runtime, mock.SMALL, tmp_path, [])
    policy = RLTStage2Policy(runtime, mock.SMALL, journal=learner.journal, monitor=monitor)
    try:
        learner.archive_version()
        seed = torch.get_rng_state()
        policy.predict(dict(MockUR10eChunkEnv().observe(), record=True))
    finally:
        server.close()
    assert len(server.probes) == 1
    assert torch.equal(seed, torch.get_rng_state())


def test_connected_client_guard_and_fk(tmp_path):
    server = viz.VizServer(port=0).start()
    runtime = mock.MockVLA()
    monitor = viz.Monitor(server, runtime, mock.SMALL, tmp_path, [])
    state = np.zeros(7)
    ref = np.tile(state, (50, 1))
    raw = ref.copy()
    raw[24, 3] = 0.09
    try:
        with connect(f"ws://127.0.0.1:{server.port}/ws") as ws:
            read(ws, lambda e: e["type"] == "ready")
            monitor.observe(0, {"state": state, "joints": np.zeros(6)}, None, 0, ref, raw, None, "rotation")
            events = read(ws, lambda e: e["type"] == "step")
            step = events[-1]
            assert step["guard"] == "rotation"
            assert step["aborted"]
            assert step["limits"] == [SafetyConfig().max_step_m * 1000, SafetyConfig().max_step_rad]
            assert step["before"][1] == pytest.approx(0.09)
            assert step["after"][1] == 0
            assert step["joints"] == [0] * 6
            assert len(step["a_exec"]) == mock.SMALL.chunk_length
    finally:
        server.close()
