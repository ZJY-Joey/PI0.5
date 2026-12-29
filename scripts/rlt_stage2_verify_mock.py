"""CPU-only integration gates. No model downloads, hardware APIs, or mounted datasets."""

import argparse
import asyncio
from contextlib import contextmanager
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["NO_PROXY"] = "127.0.0.1,localhost"

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from rlt_stage2_learner import add_training_args
from rlt_stage2_learner import start
import torch
from torch import nn

from openpi.rlt import config as stage1
from openpi.rlt import stage2_contract
from openpi.rlt.rl_token import RLTokenEncoder
from openpi.rlt.stage2.buffer import ChunkTransition
from openpi.rlt.stage2.buffer import DualReplayBuffer
from openpi.rlt.stage2.buffer import EpisodeTransitionBuilder
from openpi.rlt.stage2.buffer import Observation
from openpi.rlt.stage2.buffer import save_rows
from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import check_disk
from openpi.rlt.stage2.env_interface import CallbackRewardProvider
from openpi.rlt.stage2.env_interface import MockUR10eChunkEnv
from openpi.rlt.stage2.env_interface import collect_episode
from openpi.rlt.stage2.learner import TD3BCLearner
from openpi.rlt.stage2.networks import Stage2Actor
from openpi.rlt.stage2.networks import TwinQCritic
from openpi.rlt.stage2.policy_wrapper import RLTStage2Policy
from openpi.rlt.stage2.safety import SafetyAbortError
from openpi.rlt.stage2.safety import UR10eSafetyGuard
from openpi.rlt.stage2.vla_runtime import FrozenVLAStage2Runtime
from openpi.rlt.vla_adapter import FrozenVLA
from openpi.rlt.vla_adapter import valid_images
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

DEFAULT = Stage2Config()
SMALL = replace(DEFAULT, z_rl_dim=32, mlp_hidden_dim=32, batch_size=16, input_fusion="concat_ln", min_warmup_episodes=1)
IDENTITY = "mock-export"


def rejects(call, error=ValueError):
    try:
        call()
    except error:
        return
    raise AssertionError(f"expected {error}")


def g1(root):
    # Real 2-layer 2048-wide encoder, serialized to anonymous RAM only.
    root.mkdir()
    base = root / "model.safetensors"
    norm = root / "assets/mock/train/norm_stats.json"
    norm.parent.mkdir(parents=True)
    base.write_bytes(b"mock")
    norm.write_bytes(b"{}")
    split = root / "split.json"
    split.write_bytes(b"[]")
    enc = root / "rl_token_encoder.pt"
    with os.fdopen(ctypes.CDLL(None).memfd_create(b"stage1-mock", 0), "w+b") as memory:
        torch.save(RLTokenEncoder().state_dict(), memory)
        memory.flush()
        enc.symlink_to(f"/proc/self/fd/{memory.fileno()}")
        m = {
            "route": "A",
            "base_model_sha256": stage1.sha(base),
            "norm_stats_sha256": stage1.sha(norm),
            "tokenizer_sha256": stage1.TOKENIZER,
            "encoder_sha256": stage1.sha(enc),
            "split_sha256": stage1.sha(split),
            "prompt": stage1.PROMPT,
            "image_only": True,
            "valid_image_tokens": 512,
            "z_rl_dim": 2048,
            "residual_limit": 0.05,
            "chunk_length": 10,
            "action_dim": 7,
            "recommended_stage2_actor": "zero_init_residual",
            "letterbox": True,
            "zero_token_loss_ratio": 1.05,
            "token_feature_std": 0.02,
        }

        def load(**overrides):
            (root / "contract.json").write_text(json.dumps(m | overrides))
            return stage2_contract.load_encoder(root, root)

        with (
            patch.dict(stage1.BASE, A=m["base_model_sha256"]),
            patch.object(stage1, "NORM", m["norm_stats_sha256"]),
            patch.object(stage2_contract, "NORM", m["norm_stats_sha256"]),
        ):
            names = [k for k in m if k.endswith("_sha256")]
            for name in names:
                rejects(lambda key=name: load(**{key: "0" * 64}))
            rejects(lambda: load(zero_token_loss_ratio=1.049))
            rejects(lambda: load(token_feature_std=1e-5))
            encoder = load()
    mock = FrozenVLA.__new__(FrozenVLA)
    mock.model = nn.Linear(8, 2048).eval().requires_grad_(requires_grad=False)
    runtime = FrozenVLAStage2Runtime.__new__(FrozenVLAStage2Runtime)
    runtime.vla, runtime.encoder = mock, encoder
    pad = torch.arange(768)[None] < 512
    features = mock.model(torch.rand(1, 768, 8))
    rejects(lambda: valid_images(features, torch.ones_like(pad)))
    # Exercise the actual prefix/cache and RTC loop with a deterministic VLA double.
    runtime.device = "cpu"
    runtime.c = replace(DEFAULT, rtc=True)
    camera_keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    stats = {"q01": [-1.0] * 7, "q99": [1.0] * 7}
    mock.stats = {"state": stats, "actions": stats}
    mock.inputs = lambda f: {
        "image": dict.fromkeys(camera_keys, f["image"]),
        "image_mask": dict(zip(camera_keys, (True, True, False), strict=True)),
        "state": f["state"],
    }
    mock.tokenizer = SimpleNamespace(tokenize=lambda *_: ([1], [True]))
    mock.model.config = SimpleNamespace(action_dim=32, action_horizon=50)
    mock.model.embed_prefix = lambda *_: (features, pad, pad)
    mock.model.sample_noise = lambda shape, device: torch.ones(shape, device=device)
    cache = object()
    calls = []

    def prefix(**kwargs):
        assert kwargs["use_cache"]
        calls.append("prefix")
        return (features, None), cache

    def denoise(state, mask, kv, x, t):
        assert kv is cache
        assert state.shape == (1, 32)
        assert not t[:, :3].any()
        calls.append("expert")
        return torch.ones_like(x)

    mock.model.paligemma_with_expert = prefix
    mock.model.denoise_step = denoise
    obs = MockUR10eChunkEnv().observe()
    obs.update(prefix_actions=np.full((3, 7), 1.25), prefix_delay=3)
    with (
        patch.dict(
            sys.modules, {"openpi.models_pytorch.pi0_pytorch": SimpleNamespace(make_att_2d_masks=lambda *_: pad)}
        ),
        patch.object(mock.model, "_prepare_attention_masks_4d", lambda x: x, create=True),
    ):
        record = runtime.extract_token_and_ref_actions(obs)
    assert calls == ["prefix"] + ["expert"] * 10
    np.testing.assert_allclose(runtime.unnormalize_actions(record.reference[:3]), obs["prefix_actions"], atol=1e-6)
    np.testing.assert_allclose(record.reference[3:], 0, atol=1e-6)
    z = torch.tensor(record.z)[None]
    torch.testing.assert_close(z, encoder(*valid_images(features, pad)))
    state, ref = torch.randn(1, 7), torch.randn(1, 10, 7)
    actor, critic = Stage2Actor(), TwinQCritic()
    critic(z, state, actor(z, state, ref)).sum().backward()
    assert actor.head.weight.grad is not None
    runtime.assert_all_frozen()
    return {
        "prefix": calls.count("prefix"),
        "rtc_steps": calls.count("expert"),
        "sha_rejected": len(names),
        "collapse_rejected": 2,
        "frozen_grads": 0,
        "encoder_shape": list(z.shape),
    }


def g2():
    actor = Stage2Actor().eval()
    ref = torch.randn(16, 10, 7)
    out = actor(torch.randn(16, 2048), torch.randn(16, 7), ref)
    assert torch.equal(out, ref)
    branches = actor.fusion.branches
    dims = [b[0].out_features for b in branches]
    assert dims == [256, 64, 256]
    assert len({id(b[1]) for b in branches if isinstance(b[1], nn.LayerNorm)}) == 3
    return {"max_error": (out - ref).abs().max().item(), "branch_dims": dims}


def g3():
    learner = TD3BCLearner(replace(DEFAULT, target_noise_sigma=0))
    ref = torch.full((3, 10, 7), 1.25)
    z, state = torch.randn(3, 2048), torch.randn(3, 7)
    nn.init.constant_(learner.actor.head.bias, 100)
    out = learner.actor.eval()(z, state, ref)
    diff = (out - ref).abs().max().item()
    assert diff <= 0.050001
    assert out.min() > 1.299
    seen = []
    learner.target.register_forward_pre_hook(lambda _, args: seen.append(args[2]))
    b = {
        "next_a_tilde": ref,
        "a_tilde": -ref,
        "next_z": z,
        "next_state": state,
        "done": torch.tensor([0.0, 1.0, 0.0]),
        "rewards": torch.ones(3, 10),
    }
    y = learner.td_target(b)
    assert torch.equal(seen[0], out)
    q = learner.target(z, state, out).amin(1)
    torch.testing.assert_close(y, sum(0.99**i for i in range(10)) + 0.99**10 * (1 - b["done"]) * q)
    return {"max_residual": diff, "action": out.max().item(), "target": seen[0].max().item()}


def rows(c, n, source="online"):
    rng = np.random.default_rng(123)
    result = []
    for i in range(n):
        z = rng.normal(size=c.z_rl_dim).astype(np.float32)
        state = rng.normal(size=7).astype(np.float32)
        action = rng.normal(size=(c.chunk_length, 7)).astype(np.float32)
        r = np.zeros(c.chunk_length, np.float32)
        r[-1] = float(state[0] > 0)
        result.append(
            ChunkTransition(z, state, action, action, r, -z, -state, -action, done=i % 3 != 0, source=source, t=i)
        )
    return result


def g4():
    replay = DualReplayBuffer()
    replay.extend(rows(DEFAULT, 20, "demo"), demo=True)
    replay.extend(rows(DEFAULT, 40))
    ratio = np.mean([sum(r.source == "demo" for r in replay.sample()) / 256 for _ in range(100)])
    assert abs(ratio - 0.5) < 0.03
    obs = [Observation(np.zeros(2048), np.zeros(7), np.full((10, 7), i)) for i in range(51)]
    actions = np.repeat(np.minimum(np.arange(50), 29)[:, None], 7, axis=1)
    builder = EpisodeTransitionBuilder()
    windows = builder.build(obs, actions, ["online"] * 20 + ["human"] * 30, success=True)
    assert [r.t for r in windows] == [0, 2, 4, 6, 8, 10, 20]
    assert (windows[0].next_a_tilde == 10).all()
    assert (windows[0].a_tilde == 0).all()
    assert np.array_equal(windows[-1].a_tilde, actions[20:30])
    assert np.array_equal(windows[-2].next_a_tilde, actions[20:30])
    assert sum(r.done for r in windows) == sum(r.rewards.sum() for r in windows) == windows[-1].rewards[-1] == 1
    assert not builder.build(obs, actions * 0, ["online"] * 50, success=True)
    sparse = [o if i % 10 == 0 else None for i, o in enumerate(obs)]
    partial = actions.copy()
    partial[7:] = partial[6]
    kept = builder.build(sparse, partial, ["online"] * 50, success=True)
    assert [r.t for r in kept] == [0]
    assert kept[0].rewards[-1] == 1
    for strategy in ("uniform", "stratified"):
        replay.c = replace(DEFAULT, sampling_strategy=strategy)
        assert len(replay.sample()) == 256
    return {"demo_ratio": float(ratio), "passes": 100, "last_t": windows[-1].t, "mixed_skipped": 4, "next_ref": 10}


def g5():
    learner = TD3BCLearner()
    learner.buffer.extend(rows(DEFAULT, 40))
    old = [x.clone() for x in learner.target.parameters()]
    steps = learner.catch_up()
    metrics = [next(steps)]
    for before, current, online in zip(old, learner.target.parameters(), learner.critic.parameters(), strict=True):
        assert torch.equal(current, torch.lerp(before, online, 0.005))
    metrics.extend(steps)
    assert not list(learner.catch_up())
    losses = [m["mse"] for m in metrics]
    assert all(np.isfinite(list(m.values())).all() for m in metrics)
    first, last = float(np.mean(losses[:10])), float(np.mean(losses[-10:]))
    assert last < 0.5 * first
    assert learner.global_step == 200
    assert learner.actor_updates == 100
    ref = torch.ones(4096, 10, 7)
    dropped = learner.actor.train().condition(ref).flatten(1).sum(1)
    rate = (dropped == 0).float().mean().item()
    assert ((dropped == 0) | (dropped == 70)).all()
    assert abs(rate - 0.5) < 0.04
    assert torch.equal(learner.actor.eval().condition(ref), ref)
    full = TD3BCLearner(replace(DEFAULT, actor_mode="full_output", chunk_length=20, input_fusion="concat_ln"))
    full.buffer.extend(rows(full.c, 1))
    assert all(np.isfinite(list(m.values())).all() for m in full.catch_up())
    assert full.actor_updates == 2
    return {
        "mse_first10": first,
        "mse_last10": last,
        "critic": learner.global_step,
        "actor": learner.actor_updates,
        "batch": 256,
        "tau": 0.005,
        "dropout": rate,
        "full_C20": full.global_step,
    }


class MockVLA:
    device = "cpu"
    identity = IDENTITY

    def __init__(self):
        self.model = nn.Linear(7, SMALL.z_rl_dim).eval().requires_grad_(requires_grad=False)

    def assert_all_frozen(self):
        assert not any(p.requires_grad or p.grad is not None for p in self.model.parameters())

    def extract_token_and_ref_actions(self, obs):
        assert obs["prompt"] == stage1.PROMPT
        assert obs["image"].shape == obs["wrist_image"].shape == (224, 224, 3)
        s = obs["state"]
        z = self.model(torch.tensor(s)).numpy()
        ref = np.tile(s, (50, 1))
        ref[:, 0] += np.arange(1, 51) * 0.0008
        return Observation(z, s, self.normalize_actions(ref))

    def normalize_actions(self, x):
        return x * 100

    def unnormalize_actions(self, x):
        return x / 100


def make_learner(root):
    demo = root / "demo.npz"
    if not demo.exists():
        save_rows(demo, rows(SMALL, 4, "demo"), IDENTITY)
    return TD3BCLearner(SMALL, run_dir=root, identity=IDENTITY, demo_buffer=demo)


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            equal(v, b[k])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


def compare(a, b):
    assert a.global_step == b.global_step
    assert a.actor_updates == b.actor_updates
    assert a.buffer.size == b.buffer.size
    for k in ("actor", "critic", "target", "actor_opt", "critic_opt"):
        equal(getattr(a, k).state_dict(), getattr(b, k).state_dict())


def g6(root):
    original = make_learner(root)
    policy = RLTStage2Policy(MockVLA(), SMALL, actor_path=root / "actor_latest.pt", auto=True)
    original.export()
    assert policy.reload()
    assert not policy.reload()
    inode = policy.version[0]
    original.journal.append(rows(SMALL, 4))
    assert original.sync() == 1
    assert original.sync() == 0
    assert policy.reload()
    assert policy.version[0] != inode
    assert policy.step == 20
    equal(policy.actor.state_dict(), original.actor.state_dict())
    original.checkpoint()
    checkpoint = root / "checkpoints/latest.pt"
    parser = argparse.ArgumentParser()
    add_training_args(parser)
    args = parser.parse_args(
        [
            "--device",
            "cpu",
            "--run-dir",
            str(root),
            "--rlt-dir",
            str(root),
            "--demo-buffer",
            str(root / "demo.npz"),
            "--resume",
            str(checkpoint),
        ]
    )
    restored = start(args, SMALL, IDENTITY)
    rollback = RLTStage2Policy(policy.runtime, replace(SMALL, rtc=True), actor_path=checkpoint, auto=True)
    assert rollback.reload(trusted_checkpoint=True)
    equal(rollback.actor.state_dict(), original.actor.state_dict())
    compare(original, restored)
    assert original.buffer.size == 8
    original.journal.append(rows(SMALL, 2))
    first = list(advance(original))
    restored = make_learner(root)
    restored.resume(checkpoint)
    second = list(advance(restored))
    assert len(first) == 10
    assert first == second
    compare(original, restored)
    with original.journal.index.open("ab") as f:
        f.write(b'{"file":')
    for _ in range(3):
        restored.journal.append(rows(SMALL, 1))
        restored.sync()
        restored.checkpoint()
    assert len(list((root / "checkpoints").glob("ckpt_ep*.pt"))) == 3
    with patch("shutil.disk_usage", return_value=SimpleNamespace(free=10 * 2**30 - 1)):
        rejects(lambda: check_disk(root), OSError)
        rejects(restored.checkpoint, OSError)
    for ext in ("yaml", "json"):
        path = root / ("test." + ext)
        SMALL.save(path)
        assert Stage2Config.load(path) == SMALL
    return {
        "reloaded_step": policy.step,
        "restored_size": 8,
        "identical_steps": len(second),
        "retained": 3,
        "disk_gate": True,
    }


def advance(learner):
    for batch in learner.journal.read(learner.episodes):
        learner.buffer.extend(batch)
        learner.episodes += 1
    yield from learner.catch_up()


def g7():
    c = SafetyConfig(workspace=((-0.1, 0.1),) * 3)
    fallback = UR10eSafetyGuard(c)
    abort = UR10eSafetyGuard(replace(c, violation="abort"))
    safe = np.zeros((10, 7))
    cases = [
        ("nonfinite", 0, np.nan),
        ("nonfinite", 3, np.inf),
        ("translation", 0, c.max_step_m + 0.001),
        ("rotation", 4, np.deg2rad(5)),
        ("workspace", 2, 0.12),
        ("deviation", 6, 0.26),
    ]
    for label, axis, value in cases:
        bad = safe.copy()
        bad[0, axis] = value
        action, reason = fallback.enforce(bad, safe[0], safe)
        assert reason == label
        assert np.array_equal(action, safe)
        rejects(lambda x=bad: abort.enforce(x, safe[0], safe), SafetyAbortError)
        if label != "deviation":
            rejects(lambda x=bad: fallback.enforce(x, safe[0], x), SafetyAbortError)
    assert fallback.reason(safe, safe[0], safe, residual=np.array([0.06])) == "residual"
    return {"reasons": sorted({k for k, _, _ in cases}), "intercepted": len(cases), "fallback": len(cases)}


@contextmanager
def websocket(policy):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
    server = WebsocketPolicyServer(policy, host=host, port=port, metadata=policy.metadata)
    loop = asyncio.new_event_loop()
    task = loop.create_task(server.run())

    def serve():
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass
        finally:
            loop.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while True:
            if task.done() or time.monotonic() >= deadline:
                raise RuntimeError("server did not start")
            # A readiness probe must not compete with the server for its port.
            try:
                with urllib.request.urlopen(f"http://{host}:{port}/healthz", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.01)
        client = WebsocketClientPolicy(host, port)
        try:
            yield client
        finally:
            client._ws.close()  # noqa: SLF001
    finally:
        if not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)
        thread.join(5)
        assert not thread.is_alive()


class Human:
    def actions(self, obs, count):
        act = np.tile(obs["state"], (count, 1))
        act[:, 1] += np.arange(1, count + 1) * 0.0005
        return act


def g8(root):
    learner = make_learner(root)
    policy = RLTStage2Policy(
        MockVLA(), SMALL, actor_path=root / "actor_latest.pt", auto=True, journal=learner.journal, learner=learner
    )
    with websocket(policy) as client:
        env = MockUR10eChunkEnv()
        predicted = []
        infer = client.infer

        def checked(obs):
            reply = infer(obs)
            if "actions" in reply:
                assert reply["actions"].shape == (50, 7)
                assert np.isfinite(reply["actions"]).all()
                predicted.append((reply["mode"], reply["step"]))
            return reply

        client.infer = checked
        warm = CallbackRewardProvider(lambda obs: "failure" if obs["state"][0] > 0.007 else None)
        assert collect_episode(client, env, warm)["transitions"] == 1
        assert env.stopped
        assert learner.ready
        assert learner.global_step == 5
        env = MockUR10eChunkEnv()

        def intervene(obs):
            if obs["state"][1] > 0.004:
                return "success"
            if obs["state"][0] > 0.006:
                return "intervene"
            return None

        assert collect_episode(client, env, CallbackRewardProvider(intervene), Human())["transitions"] == 2
        trained = learner.buffer.online_pool
        assert [r.source for r in trained] == ["warmup", "online", "human"]
        assert trained[-1].done
        assert trained[-1].rewards[-1] == 1
        assert trained[0].rewards.sum() == 0
        assert np.array_equal(trained[-1].a_tilde, trained[-1].action)
        assert learner.global_step == len(trained) * 5
        client.infer(env.observe())
        assert predicted[0] == ("vla_only", 0)
        assert predicted[1] == ("rlt_actor", 5)
        assert predicted[-1] == ("rlt_actor", 15)
        assert collect_episode(client, env, CallbackRewardProvider(lambda _: "discard"))["transitions"] == 0
        rejects(lambda: collect_episode(client, env, CallbackRewardProvider(lambda _: "stop")), KeyboardInterrupt)
        assert env.stopped
    return {
        "shape": [50, 7],
        "predictions": predicted,
        "transitions": len(trained),
        "updates": learner.global_step,
        "reward": 1,
    }


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    np.random.seed(42)
    random.seed(42)
    torch.manual_seed(42)
    started = time.monotonic()
    report = {}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for i, fn in enumerate((g1, g2, g3, g4, g5, g6, g7, g8), 1):
            result = fn(root / f"g{i}") if i in (1, 6, 8) else fn()
            report[f"G{i}"] = result
            print(f"G{i} PASS {json.dumps(result)}", flush=True)
    print(
        json.dumps(
            {"passed": len(report), "device": "cpu", "seconds": round(time.monotonic() - started, 3), "gates": report}
        )
    )


if __name__ == "__main__":
    main()
