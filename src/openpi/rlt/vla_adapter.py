"""Frozen pi0.5 prefix extraction for the two-camera UR10e preset."""
# ruff: noqa: PLC0415 -- keep model dependencies out of offline training.

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from openpi.rlt.config import PROMPT
from openpi.rlt.config import TOKENIZER
from openpi.rlt.config import bases
from openpi.rlt.config import check
from openpi.rlt.config import read


def valid_images(x, pad):
    if (
        pad.dtype != torch.bool
        or pad.shape != x.shape[:2]
        or pad.shape[1] < 768
        or not pad[:, :512].all()
        or pad[:, 512:768].any()
    ):
        raise ValueError("expected 512 valid image tokens and 256 masked placeholders")
    return x[:, :512].detach(), pad[:, :512]


def normalize(x, stats):
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
    return (x - lo) / (hi - lo + 1e-6) * 2 - 1


class FrozenVLA:
    def __init__(self, route, root, device="cuda"):
        from openpi.models.pi0_config import Pi0Config
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.policies.ur10e_vegetable_policy import VegetableInputs
        from openpi.training.config import PytorchVlmLoraConfig

        weights, norm = bases(route, root)
        self.stats = read(norm)["norm_stats"]
        check(Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model", TOKENIZER)
        self.tokenizer = PaligemmaTokenizer(200)
        self.inputs = VegetableInputs(letterbox=True)
        cfg = Pi0Config(
            pi05=True,
            pytorch_compile_mode=None,
            pytorch_image_augmentation=False,
            rtc_training_max_delay=15,
            action_loss_dim=7,
        )
        train = SimpleNamespace(model=cfg, pytorch_vlm_lora=PytorchVlmLoraConfig(rank=16, alpha=32.0))
        self.device = device
        self.model = cfg.load_pytorch(train, str(weights)).eval().requires_grad_(requires_grad=False).to(device)
        if sum(k.endswith((".up.weight", ".down.weight")) for k in self.model.state_dict()) != 470:
            raise ValueError("unexpected adapters")
        self.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        self.check_frozen()

    def check_frozen(self):
        if self.model.training or any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise ValueError("VLA must be frozen with no gradient")

    @torch.no_grad()
    def __call__(self, frames):
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        batch = [self.inputs(f) for f in frames]
        tokens, masks = zip(
            *(self.tokenizer.tokenize(PROMPT, normalize(f["state"], self.stats["state"])) for f in batch), strict=True
        )

        def tensor(values):
            return torch.as_tensor(np.stack(values), device=self.device)

        keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        images = [tensor([f["image"][k] for f in batch]).permute(0, 3, 1, 2).float() / 127.5 - 1 for k in keys]
        valid = [tensor([f["image_mask"][k] for f in batch]) for k in keys]
        x, pad, att = self.model.embed_prefix(images, valid, tensor(tokens), tensor(masks))
        bias = self.model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))  # noqa: SLF001
        (features, _), _ = self.model.paligemma_with_expert(
            attention_mask=bias,
            position_ids=pad.cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[x, None],
            use_cache=False,
        )
        return valid_images(features, pad)
