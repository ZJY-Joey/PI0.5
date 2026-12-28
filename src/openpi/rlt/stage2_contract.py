"""Stage 2 inference only. No robot connection or action execution."""

from pathlib import Path

import torch
from torch import nn

from openpi.rlt.config import BASE
from openpi.rlt.config import NORM
from openpi.rlt.config import PROMPT
from openpi.rlt.config import TOKENIZER
from openpi.rlt.config import Config
from openpi.rlt.config import bases
from openpi.rlt.config import check
from openpi.rlt.config import read
from openpi.rlt.rl_token import RLTokenEncoder
from openpi.rlt.rl_token import gate


class Actor(nn.Module):
    def __init__(self, chunk=10, limit=0.05, *, full_output=False, dim=2048):
        super().__init__()
        self.limit = limit
        self.chunk = chunk
        self.full_output = full_output
        self.net = nn.Sequential(nn.Linear(dim + 7 + chunk * 7, 256), nn.SiLU(), nn.Linear(256, chunk * 7))
        if not full_output:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, state, reference):
        if reference.shape != (z.size(0), self.chunk, 7) or state.shape != (z.size(0), 7):
            raise ValueError("expected [B,7] state and [B,C,7] reference")
        raw = self.net(torch.cat([z, state, reference.flatten(1)], 1)).view_as(reference)
        return raw if self.full_output else reference + self.limit * raw.tanh()


def load_encoder(directory, base, device="cpu", *, diagnostic=False):
    d = Path(directory)
    m = read(d / "contract.json")
    route = m["route"]
    bases(route, base)
    expected = {
        "base_model_sha256": BASE[route],
        "norm_stats_sha256": NORM,
        "tokenizer_sha256": TOKENIZER,
        "prompt": PROMPT,
        "image_only": True,
        "valid_image_tokens": 512,
        "z_rl_dim": 2048,
        "residual_limit": 0.05,
        "chunk_length": 10,
        "action_dim": 7,
        "recommended_stage2_actor": "zero_init_residual",
        "letterbox": True,
    }
    if any(m.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible Stage 2 contract")
    if not diagnostic and not gate(m["zero_token_loss_ratio"], m["token_feature_std"]):
        raise ValueError("collapse gate failed")
    file = d / "rl_token_encoder.pt"
    check(file, m["encoder_sha256"])
    check(d / "split.json", m["split_sha256"])
    enc = RLTokenEncoder(Config())
    enc.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    return enc.requires_grad_(requires_grad=False).eval().to(device)
