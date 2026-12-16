"""Exercise the actual PyTorch pi0.5 + LoRA + RTC graph on CPU with reduced layer widths."""

import dataclasses
import json
import os
from pathlib import Path
import tempfile
from unittest import mock

import jax
import numpy as np
import safetensors.torch
import torch

from examples.ur10e_recap.test_pipeline import fixture
from openpi.models_pytorch import gemma_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.policies.policy_config import create_trained_policy
from openpi.shared import normalize
from openpi.training.config import get_config
from openpi.training.recap import policy
from openpi.training.recap import read_json
from openpi.training.recap import sha256

_PALI = gemma_pytorch.PaliGemmaForConditionalGeneration


def compact(config):
    cfg = config
    # The default HF vision widths are hardcoded for Gemma 2B in the production wrapper.
    vision = cfg.vision_config
    vision.hidden_size = vision.projection_dim = cfg.text_config.hidden_size
    vision.num_hidden_layers = 1
    vision.intermediate_size = 128
    vision.num_attention_heads = 4
    vision.patch_size = 32
    cfg.projection_dim = cfg.text_config.hidden_size
    return _PALI(cfg)


def exercise(root):
    torch.manual_seed(1)
    cfg = get_config("pi05_ur10e_yellow_v5_joint")
    cfg = dataclasses.replace(
        cfg,
        pytorch_weight_path=str(root / "parent"),
        num_workers=0,
        model=dataclasses.replace(cfg.model, paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32"),
    )
    model = PI0Pytorch(cfg.model)
    model.train_action_expert_only()
    model.gradient_checkpointing_enable()
    lora = cfg.pytorch_vlm_lora
    adapters = model.paligemma_with_expert.add_vlm_lora(lora.rank, lora.alpha, lora.dropout)
    parent = root / "parent/model.safetensors"
    safetensors.torch.save_model(model, parent)
    manifest = root / "corrections/manifest.json"
    branch = read_json(manifest)
    branch[0]["model_sha256"] = sha256(parent)
    manifest.write_text(json.dumps(branch))
    batches, dc, provenance = policy.make_loader(cfg)
    obs, actions, weights, src, indicator = next(batches)
    # One from each source plus a pair of opposite conditions.
    idx = torch.stack(
        [torch.where(src == i)[0][0] for i in range(3)] + [torch.where(indicator == sign)[0][0] for sign in (1, -1)]
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    loss, _, _ = policy.weighted_rtc(
        model, jax.tree.map(lambda x: x[idx], obs), actions[idx], weights[idx], src[idx], policy.recipe(cfg)[1]
    )
    loss.backward()
    a = sum(p.grad.norm().item() for p in adapters if p.grad is not None)
    b = model.action_out_proj.weight.grad.norm().item()
    assert np.isfinite([loss.item(), a, b]).all()
    assert min(a, b) > 0
    opt.step()
    print("loss", loss.item(), "LoRA", a, "expert", b)
    out = root / "v5"
    normalize.save(out / "assets" / dc.asset_id, dc.norm_stats)
    (out / "sources.json").write_text(json.dumps(provenance))
    safetensors.torch.save_model(model, out / "model.safetensors")
    loaded = create_trained_policy(cfg, out, pytorch_device="cpu", rtc_mode="v2", rtc_denoise_steps=2)
    rgb = np.zeros((168, 224, 3), np.uint8)
    request = {"image": rgb, "wrist_image": rgb, "state": np.zeros(7, "f")}
    # Use identical initial noise to test the effect of the discrete condition.
    noise = np.zeros((50, 32), "f")
    pos = loaded.infer(request, noise=noise)["actions"]
    neg = loaded.infer({**request, "advantage": -1}, noise=noise)["actions"]
    assert pos.shape == (50, 7)
    assert np.isfinite(pos).all()
    assert np.isfinite(neg).all()
    assert np.max(abs(pos - neg)) > 0
    prefixed = loaded.infer({**request, "prefix_actions": pos[:5].astype("f"), "prefix_delay": 5}, noise=noise)[
        "actions"
    ]
    np.testing.assert_allclose(prefixed[:5], pos[:5], atol=1e-4)
    print("RTC inference", pos.shape, "condition delta", np.max(abs(pos - neg)))


def test_small_pi05():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with (
            mock.patch.dict(os.environ, fixture(root)),
            mock.patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", compact),
        ):
            exercise(root)


if __name__ == "__main__":
    test_small_pi05()
