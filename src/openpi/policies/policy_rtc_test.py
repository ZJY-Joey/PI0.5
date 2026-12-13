"""Unit tests for V1 (guided) and V2 (trained) RTC policy inference and serve_policy wiring."""

from collections import deque
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi import transforms as _transforms
from openpi.models_pytorch import pi0_pytorch
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config


class _FakeRtcModel:
    def __init__(self, *, pi05: bool = True, max_delay: int = 15, action_horizon: int = 50, action_loss_dim: int = 7):
        self.config = SimpleNamespace(
            pi05=pi05,
            rtc_training_max_delay=max_delay,
            action_horizon=action_horizon,
            action_dim=32,
            action_loss_dim=action_loss_dim,
        )
        self.calls: list[dict] = []
        self.requires_grad_calls: list[bool] = []

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def requires_grad_(self, *, requires_grad: bool = True):
        self.requires_grad_calls.append(requires_grad)
        return self

    def sample_actions(self, device, observation, **kwargs):
        self.calls.append({"device": device, "observation": observation, "kwargs": dict(kwargs)})
        out = torch.zeros((1, self.config.action_horizon, self.config.action_dim), dtype=torch.float32)
        if kwargs.get("prefix_actions") is not None and kwargs.get("prefix_delay", 0) > 0:
            prefix = kwargs["prefix_actions"]
            delay = kwargs["prefix_delay"]
            out[:, :delay, : prefix.shape[-1]] = prefix[:, :delay].detach().cpu()
        elif kwargs.get("rtc_guidance") is not None:
            prefix, delay = kwargs["rtc_guidance"]
            out[:, :delay, : prefix.shape[-1]] = prefix[:, :delay].detach().cpu()
        return out


class _ScaleActionTransform(_transforms.DataTransformFn):
    """Deterministic affine action normalization + 32D zero padding for testing."""

    def __call__(self, data: dict) -> dict:
        out = dict(data)
        if "actions" in out:
            actions = np.asarray(out["actions"], dtype=np.float32)
            norm = (actions - 1.0) / 2.0
            padded = np.zeros((len(norm), 32), dtype=np.float32)
            padded[:, : norm.shape[1]] = norm
            out["actions"] = padded
        return out


class _UnscaleActionTransform(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        out = dict(data)
        out["actions"] = np.asarray(out["actions"], dtype=np.float32)[:, :7] * 2.0 + 1.0
        return out


def _make_obs(*, rtc=None) -> dict:
    obs = {
        "image": {"base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8)},
        "image_mask": {"base_0_rgb": np.True_},
        "state": np.zeros((7,), dtype=np.float32),
        "tokenized_prompt": np.zeros((8,), dtype=np.int32),
        "tokenized_prompt_mask": np.ones((8,), dtype=np.bool_),
    }
    if rtc is not None:
        obs["rtc"] = rtc
    return obs


def test_v2_trained_rtc_infer_d0_and_prefix_conditioning():
    model = _FakeRtcModel(pi05=True, max_delay=15)
    policy = _policy.Policy(
        model,
        transforms=[_ScaleActionTransform()],
        output_transforms=[_UnscaleActionTransform()],
        pytorch_device="cpu",
        is_pytorch=True,
        rtc_mode="v2",
        rtc_denoise_steps=6,
    )
    assert model.requires_grad_calls == []

    # Chunk 0 (d=0): no rtc field, still uses 6 denoising steps and no prefix args.
    out0 = policy.infer(_make_obs())
    assert out0["actions"].shape == (50, 7)
    assert model.calls[-1]["kwargs"] == {"num_steps": 6}

    # Prefetched chunk: backend passes 30 remaining actions with inference_delay=10.
    raw_prev = np.arange(30 * 7, dtype=np.float32).reshape(30, 7) * 0.01
    out1 = policy.infer(_make_obs(rtc={"previous_actions": raw_prev, "inference_delay": 10}))
    kwargs = model.calls[-1]["kwargs"]
    assert kwargs["num_steps"] == 6
    assert kwargs["prefix_delay"] == 10
    assert "rtc_guidance" not in kwargs
    prefix_tensor = kwargs["prefix_actions"]
    assert tuple(prefix_tensor.shape) == (1, 10, 7)
    expected_norm = (raw_prev[:10] - 1.0) / 2.0
    np.testing.assert_allclose(prefix_tensor[0].numpy(), expected_norm, atol=1e-6)
    np.testing.assert_allclose(out1["actions"][:10], raw_prev[:10], atol=1e-5)
    request = {**_make_obs(), "prefix_actions": raw_prev[:5], "prefix_delay": 5}
    out2 = policy.infer(request)
    assert model.calls[-1]["kwargs"]["prefix_delay"] == 5
    np.testing.assert_allclose(out2["actions"][:5], raw_prev[:5], atol=1e-5)
    policy.infer({**_make_obs(), "prefix_delay": 0})
    assert model.calls[-1]["kwargs"] == {"num_steps": 6}


def test_v1_guided_rtc_infer_full_overlap():
    model = _FakeRtcModel(pi05=True, max_delay=0)
    policy = _policy.Policy(
        model,
        transforms=[_ScaleActionTransform()],
        output_transforms=[_UnscaleActionTransform()],
        pytorch_device="cpu",
        is_pytorch=True,
        rtc_mode="v1",
        rtc_denoise_steps=6,
        rtc_prefix_attention_schedule="linear",
    )
    assert model.requires_grad_calls == [False]

    # Chunk 0 (no rtc field): standard default denoising kwargs.
    policy.infer(_make_obs())
    assert model.calls[-1]["kwargs"] == {}

    # Guided chunk: V1 preserves the full 30-step overlap for soft-decayed guidance.
    raw_prev = np.arange(30 * 7, dtype=np.float32).reshape(30, 7) * 0.01
    policy.infer(_make_obs(rtc={"previous_actions": raw_prev, "inference_delay": 10}))
    kwargs = model.calls[-1]["kwargs"]
    assert kwargs["num_steps"] == 6
    assert kwargs["rtc_prefix_attention_schedule"] == "linear"
    assert "prefix_actions" not in kwargs
    guided_prefix, guided_delay = kwargs["rtc_guidance"]
    assert guided_delay == 10
    assert tuple(guided_prefix.shape) == (1, 30, 7)
    np.testing.assert_allclose(guided_prefix[0].numpy(), (raw_prev - 1.0) / 2.0, atol=1e-6)


def test_v1_guidance_weights_and_mutual_exclusion():
    weights_exp = pi0_pytorch.PI0Pytorch._rtc_guidance_weights(30, 10, "exp", torch.device("cpu"))  # noqa: SLF001
    weights_lin = pi0_pytorch.PI0Pytorch._rtc_guidance_weights(30, 10, "linear", torch.device("cpu"))  # noqa: SLF001
    assert tuple(weights_exp.shape) == (30,)
    assert torch.allclose(weights_exp[:10], torch.ones(10))
    assert torch.allclose(weights_lin[:10], torch.ones(10))
    assert 0.0 < float(weights_exp[-1]) < float(weights_lin[-1])

    with pytest.raises(ValueError, match="Unknown RTC prefix attention schedule"):
        pi0_pytorch.PI0Pytorch._rtc_guidance_weights(30, 10, "cosine", torch.device("cpu"))  # noqa: SLF001


def test_rtc_validation_errors():
    # V2 rejects non-RTC-trained models.
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        _policy.Policy(_FakeRtcModel(max_delay=0), is_pytorch=True, rtc_mode="v2", rtc_denoise_steps=6)

    # Non-PyTorch model rejected for both V1 and V2.
    for mode in ("v1", "v2"):
        with pytest.raises(ValueError, match="PyTorch pi0.5"):
            _policy.Policy(_FakeRtcModel(max_delay=15), is_pytorch=False, rtc_mode=mode, rtc_denoise_steps=6)

    # rtc_denoise_steps without rtc_mode rejected.
    with pytest.raises(ValueError, match="rtc_mode"):
        _policy.Policy(_FakeRtcModel(max_delay=15), is_pytorch=True, rtc_mode=None, rtc_denoise_steps=6)

    # RTC request rejected when server did not enable --rtc.
    policy_no_rtc = _policy.Policy(_FakeRtcModel(max_delay=15), is_pytorch=True)
    with pytest.raises(ValueError, match="serve_policy.py --rtc"):
        policy_no_rtc.infer(
            _make_obs(rtc={"previous_actions": np.zeros((10, 7), dtype=np.float32), "inference_delay": 5})
        )

    policy_v2 = _policy.Policy(_FakeRtcModel(max_delay=15), is_pytorch=True, rtc_mode="v2", rtc_denoise_steps=6)
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        policy_v2.infer(_make_obs(rtc={"previous_actions": np.zeros((20, 7), dtype=np.float32), "inference_delay": 16}))

    for bad_rtc in (
        {"previous_actions": np.zeros((5, 7), dtype=np.float32), "inference_delay": 6},
        {"previous_actions": np.zeros((10, 7), dtype=np.float32), "inference_delay": 0},
        {"previous_actions": np.zeros((10, 7), dtype=np.float32), "inference_delay": True},
        {"previous_actions": np.zeros((10, 6), dtype=np.float32), "inference_delay": 5},
        {"previous_actions": np.full((10, 7), np.nan, dtype=np.float32), "inference_delay": 5},
    ):
        with pytest.raises(ValueError, match="Invalid RTC prefix or inference delay"):
            policy_v2.infer(_make_obs(rtc=bad_rtc))


def test_serve_policy_create_policy_v1_and_v2_wiring(monkeypatch):
    serve_path = Path(__file__).resolve().parents[3] / "scripts" / "serve_policy.py"
    spec = importlib.util.spec_from_file_location("serve_policy_under_test", serve_path)
    assert spec is not None
    assert spec.loader is not None
    serve_policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_policy)

    captured = {}

    def fake_create_trained_policy(config, checkpoint_dir, **kwargs):
        captured["config"] = config
        captured["checkpoint_dir"] = checkpoint_dir
        captured["kwargs"] = kwargs
        return SimpleNamespace(metadata=config.policy_metadata)

    monkeypatch.setattr(_policy_config, "create_trained_policy", fake_create_trained_policy)

    # V2 (default) rejects non-RTC-trained Stage 1 config.
    bad_v2 = serve_policy.Args(
        rtc=True,
        rtc_version="v2",
        policy=serve_policy.Checkpoint(config="pi05_ur10e_vegetable_stage1_action_expert", dir="/tmp/ckpt"),
    )
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        serve_policy.create_policy(bad_v2)

    # V1 accepts Stage 1 config with inference-time guidance schedule.
    good_v1 = serve_policy.Args(
        rtc=True,
        rtc_version="v1",
        rtc_prefix_attention_schedule="linear",
        policy=serve_policy.Checkpoint(config="pi05_ur10e_vegetable_stage1_action_expert", dir="/tmp/ckpt"),
    )
    policy_v1 = serve_policy.create_policy(good_v1)
    assert captured["config"].model.pytorch_compile_mode is None
    assert captured["kwargs"]["rtc_mode"] == "v1"
    assert captured["kwargs"]["rtc_denoise_steps"] == 6
    assert captured["kwargs"]["rtc_prefix_attention_schedule"] == "linear"
    meta_v1 = serve_policy.build_policy_metadata(good_v1, policy_v1)
    assert meta_v1["rtc"] is True
    assert meta_v1["rtc_mode"] == "v1"
    assert meta_v1["rtc_prefix_attention_schedule"] == "linear"

    # V2 accepts all157 trained-RTC config.
    good_v2 = serve_policy.Args(
        rtc=True,
        policy=serve_policy.Checkpoint(config="pi05_ur10e_vegetable_all157_action_expert_rtc", dir="/tmp/ckpt"),
    )
    policy_v2 = serve_policy.create_policy(good_v2)
    assert captured["config"].name == "pi05_ur10e_vegetable_all157_action_expert_rtc"
    assert captured["config"].model.pytorch_compile_mode is None
    assert captured["kwargs"]["rtc_mode"] == "v2"
    assert captured["kwargs"]["rtc_denoise_steps"] == 6
    meta_v2 = serve_policy.build_policy_metadata(good_v2, policy_v2)
    assert meta_v2["rtc"] is True
    assert meta_v2["rtc_mode"] == "v2"
    assert "rtc_prefix_attention_schedule" not in meta_v2


def test_adaptive_rtc_v2_uses_median_websocket_latency():
    client_path = Path(__file__).resolve().parents[3] / "examples" / "ur10e_basket" / "manual_chunk_ur10e.py"
    spec = importlib.util.spec_from_file_location("manual_chunk_ur10e_under_test", client_path)
    assert spec is not None
    assert spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    window = deque(maxlen=16)
    assert client.compute_rtc_lead(window, min_lead=1, max_lead=15) == 1
    window.extend([0.125, 0.139, 0.300])
    assert client.compute_rtc_lead(window, min_lead=1, max_lead=15) == 5
    assert client.compute_rtc_lead([0.020], min_lead=1, max_lead=15) == 1
    assert client.compute_rtc_lead([0.600], min_lead=1, max_lead=15) == 15


def test_adaptive_rtc_aligns_to_executed_ticks():
    path = Path(__file__).resolve().parents[3] / "examples" / "ur10e_capture" / "ur_capture" / "policy_timing.py"
    spec = importlib.util.spec_from_file_location("policy_timing_under_test", path)
    assert spec is not None
    assert spec.loader is not None
    timing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timing)

    predicted_delay = 5
    request_index = 20 - predicted_delay
    chunk = np.arange(50)
    assert chunk[timing.aligned_offset(request_index, 21, len(chunk))] == 6
    with pytest.raises(ValueError, match="outside the action horizon"):
        timing.aligned_offset(request_index, request_index + len(chunk), len(chunk))


def test_list_sibling_checkpoints_and_space_stop(tmp_path):
    client_path = Path(__file__).resolve().parents[3] / "examples" / "ur10e_basket" / "manual_chunk_ur10e.py"
    spec = importlib.util.spec_from_file_location("manual_chunk_ur10e_switch_test", client_path)
    assert spec is not None
    assert spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    for name in ("10000", "3000", "4000", "best"):
        ckpt = tmp_path / name
        ckpt.mkdir()
        (ckpt / "model.safetensors").write_bytes(b"ok")
    (tmp_path / "empty_dir").mkdir()
    (tmp_path / "README.txt").write_text("ignore", encoding="utf-8")

    parent, names = client.list_sibling_checkpoints(tmp_path / "best")
    assert parent == tmp_path
    assert names == ["3000", "4000", "10000", "best"]

    class _FakeBackend:
        supports_final_block = True
        supports_adaptive_handoff = True

        def __init__(self):
            self.submitted = 0
            self.stopped = 0
            self.polls = 0

        def submit(self, *_args, **_kwargs):
            self.submitted += 1

        def poll(self):
            self.polls += 1

        def stop(self):
            self.stopped += 1

    backend = _FakeBackend()
    now = 1000.0
    stop_after_polls = {"count": 0}

    def should_stop():
        stop_after_polls["count"] += 1
        return stop_after_polls["count"] >= 4

    def fake_observe(_started, *, snapshot=None):
        del snapshot
        return {"state": np.zeros(7, dtype=np.float32)}, now

    def fake_request(_obs):
        return np.zeros((client.STAGE1_HORIZON, 7), dtype=np.float32)

    orig_monotonic = client.time.monotonic
    client.time.monotonic = lambda: now
    try:
        status = client.run_openpi_stage1(
            fake_request,
            fake_observe,
            lambda: None,
            backend,
            20,
            None,
            rtc_prefix=lambda x: x,
            rtc_mode="v2",
            rtc_max_delay=15,
            max_steps=900,
            stop_requested=should_stop,
        )
    finally:
        client.time.monotonic = orig_monotonic

    assert status == "stopped"
    assert backend.submitted == 1
    assert backend.stopped == 1
