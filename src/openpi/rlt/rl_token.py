"""Stage 1 transformer bottleneck with explicit validity masks."""

import torch
from torch import nn

from openpi.rlt.config import Config

DEFAULT = Config()


def layer(c):
    return nn.TransformerEncoderLayer(
        c.embedding_dim, c.heads, c.dim_feedforward, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )


def position(n, c):
    return nn.Parameter(torch.randn(1, n, c.embedding_dim) * 0.02)


def padding(mask):
    # A fully valid batch can use SDPA without materializing a dense mask.
    return None if mask.all() else ~mask


class RLTokenEncoder(nn.Module):
    def __init__(self, c=DEFAULT):
        super().__init__()
        self.token = position(1, c)
        self.pos_embed = position(c.valid_image_tokens + 1, c)
        self.layers = nn.ModuleList(layer(c) for _ in range(c.encoder_layers))
        self.norm = nn.LayerNorm(c.embedding_dim)

    def forward(self, x, mask):
        if x.shape[:2] != mask.shape or x.shape[1] + 1 != self.pos_embed.size(1) or mask.dtype != torch.bool:
            raise ValueError("invalid encoder shape/mask")
        h = torch.cat([x.detach(), self.token.expand(x.size(0), -1, -1)], 1) + self.pos_embed
        key = padding(nn.functional.pad(mask, (0, 1), value=True))
        for block in self.layers:
            h = block(h, src_key_padding_mask=key)
        return self.norm(h[:, -1])


class Stage1(nn.Module):
    def __init__(self, mode, c=DEFAULT):
        super().__init__()
        if mode not in ("causal", "cross"):
            raise ValueError(mode)
        self.encoder = RLTokenEncoder(c)
        self.mode = mode
        self.pos_embed = position(c.valid_image_tokens, c)
        self.layers = nn.ModuleList(
            layer(c)
            if mode == "causal"
            else nn.TransformerDecoderLayer(
                c.embedding_dim,
                c.heads,
                c.dim_feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(c.decoder_layers)
        )
        self.register_buffer(
            "future", torch.ones(c.valid_image_tokens, c.valid_image_tokens, dtype=torch.bool).triu(1), persistent=False
        )
        self.head = nn.Sequential(nn.LayerNorm(c.embedding_dim), nn.Linear(c.embedding_dim, c.embedding_dim))

    def decode(self, z, mask, teacher=None):
        memory = z[:, None]
        if self.mode == "causal":
            h = torch.cat([memory, teacher[:, :-1].detach().masked_fill(~mask[:, :-1, None], 0)], 1) + self.pos_embed
            key = padding(nn.functional.pad(mask[:, :-1], (1, 0), value=True))
            for block in self.layers:
                h = block(h, src_mask=self.future, src_key_padding_mask=key, is_causal=True)
        else:
            h = self.pos_embed.expand(z.size(0), -1, -1)
            key = padding(mask)
            for block in self.layers:
                h = block(h, memory, tgt_key_padding_mask=key)
        return self.head(h)

    def forward(self, x, mask):
        z = self.encoder(x, mask)
        return self.decode(z, mask, x if self.mode == "causal" else None)


def mse(y, x, mask):
    return ((y.float() - x.detach().float()).square().mean(-1) * mask).sum() / mask.sum().clamp_min(1)


def gate(ratio, std):
    return ratio >= 1.05 and std > 1e-5
