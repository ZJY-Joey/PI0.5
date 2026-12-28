"""Stage 1-compatible image features and V2 reference from the same VLM pass."""

from pathlib import Path

import numpy as np
import torch

from openpi.rlt.config import PROMPT
from openpi.rlt.config import read
from openpi.rlt.config import sha
from openpi.rlt.stage2.buffer import Observation
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2_contract import load_encoder
from openpi.rlt.vla_adapter import FrozenVLA
from openpi.rlt.vla_adapter import normalize
from openpi.rlt.vla_adapter import valid_images

DEFAULT = Stage2Config()


class FrozenVLAStage2Runtime:
    def __init__(self, rlt_dir, vla_dir, c=DEFAULT, device="cpu"):
        torch.backends.mha.set_fastpath_enabled(False)
        self.c, self.device = c, device
        contract = Path(rlt_dir) / "contract.json"
        self.identity = sha(contract)
        self.encoder = load_encoder(rlt_dir, vla_dir, device)
        self.vla = FrozenVLA(read(contract)["route"], vla_dir, device)
        self.assert_all_frozen()

    def assert_all_frozen(self):
        self.vla.check_frozen()
        if self.encoder.training or any(p.requires_grad or p.grad is not None for p in self.encoder.parameters()):
            raise ValueError("encoder is not frozen")

    def normalize_state(self, x):
        return normalize(np.asarray(x), self.vla.stats["state"]).astype(np.float32)

    def normalize_actions(self, x):
        return normalize(np.asarray(x), self.vla.stats["actions"]).astype(np.float32)

    def unnormalize_actions(self, x):
        stats = self.vla.stats["actions"]
        lo, hi = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        return ((x + 1) * 0.5 * (hi - lo + 1e-6) + lo).astype(np.float32)

    @torch.no_grad()
    def encode_demo(self, frames):
        features, mask = self.vla(frames)
        return self.encoder(features.float(), mask).cpu().numpy()

    @torch.no_grad()
    def extract_token_and_ref_actions(self, obs):
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # noqa: PLC0415

        if obs.get("prompt", PROMPT) != PROMPT:
            raise ValueError("unexpected prompt")
        f = self.vla.inputs(obs)
        state = self.normalize_state(f["state"])
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("invalid state")
        tokens, masks = self.vla.tokenizer.tokenize(PROMPT, normalize(f["state"], self.vla.stats["state"]))

        def batch(x):
            return torch.tensor(np.asarray(x), device=self.device)[None]

        keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        images = [batch(f["image"][k]).permute(0, 3, 1, 2).float() / 127.5 - 1 for k in keys]
        valid = [batch(f["image_mask"][k]) for k in keys]
        model = self.vla.model
        x, pad, att = model.embed_prefix(images, valid, batch(tokens), batch(masks))
        bias = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))  # noqa: SLF001
        (features, _), cache = model.paligemma_with_expert(
            attention_mask=bias,
            position_ids=pad.cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[x, None],
            use_cache=True,
        )
        features, mask = valid_images(features, pad)
        z = self.encoder(features.float(), mask)
        ref = self.denoise(model, obs, batch(state), pad, cache)
        return Observation(z[0].cpu().numpy(), state, ref[0, :, :7].float().cpu().numpy())

    def denoise(self, model, obs, state, pad, cache):
        if model.config.action_horizon != 50 or cache is None:
            raise ValueError("invalid VLA horizon/cache")
        dim = model.config.action_dim
        state = torch.nn.functional.pad(state, (0, dim - 7))
        x = model.sample_noise((1, 50, dim), self.device)
        delay = int(obs.get("prefix_delay", 0))
        if not 0 <= delay <= 15 or (delay and not self.c.rtc) or ("prefix_actions" in obs) != bool(delay):
            raise ValueError("invalid RTC V2 request")
        if delay:
            prefix = self.normalize_actions(obs["prefix_actions"])
            if prefix.shape != (delay, 7) or not np.isfinite(prefix).all():
                raise ValueError("invalid RTC prefix")
            fixed = torch.nn.functional.pad(torch.as_tensor(prefix, device=self.device), (0, dim - 7))
            x[:, :delay] = fixed
        dt = -1.0 / self.c.denoise_steps
        time = torch.ones((1, 50) if delay else (1,), device=self.device)
        for _ in range(self.c.denoise_steps):
            if delay:
                time[:, :delay] = 0
            x = x + dt * model.denoise_step(state, pad, cache, x, time)
            if delay:
                x[:, :delay] = fixed
            time = time + dt
        return x
