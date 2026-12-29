"""Chunk policy and independent Q heads. Only the residual is bounded."""

import torch
from torch import nn

from openpi.rlt.stage2.config import RTC_LEAD
from openpi.rlt.stage2.config import Stage2Config

DEFAULT = Stage2Config()


class InputFusionEncoder(nn.Module):
    def __init__(self, c, extra_state=0):
        super().__init__()
        dims = (c.z_rl_dim, c.proprio_dim + extra_state, c.chunk_length * c.action_dim)
        self.concat = c.input_fusion == "concat_ln"
        if self.concat:
            self.width = sum(dims)
            self.norm = nn.LayerNorm(self.width)
        else:
            self.width = 576
            self.branches = nn.ModuleList(
                nn.Sequential(nn.Linear(n, m), nn.LayerNorm(m), nn.Tanh() if i else nn.Identity())
                for i, (n, m) in enumerate(zip(dims, (256, 64, 256), strict=True))
            )

    def forward(self, z, state, action):
        parts = (z, state, action.flatten(1))
        if self.concat:
            return self.norm(torch.cat(parts, dim=1))
        return torch.cat([layer(x) for layer, x in zip(self.branches, parts, strict=True)], dim=1)


class ChunkNet(nn.Module):
    def __init__(self, c, out, *, extra_state=0):
        super().__init__()
        self.fusion = InputFusionEncoder(c, extra_state)
        width = self.fusion.width
        layers = []
        for _ in range(c.mlp_num_layers):
            layers.extend([nn.Linear(width, c.mlp_hidden_dim), nn.LayerNorm(c.mlp_hidden_dim), nn.GELU()])
            width = c.mlp_hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(width, out)

    def forward(self, z, state, action):
        return self.head(self.trunk(self.fusion(z, state, action)))


class Stage2Actor(ChunkNet):
    def __init__(self, c=DEFAULT):
        super().__init__(c, c.chunk_length * c.action_dim)
        self.c = c
        if c.actor_mode == "zero_init_residual":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def condition(self, ref):
        if not self.training:
            return ref
        return ref.masked_fill(torch.rand(len(ref), 1, 1, device=ref.device) < self.c.ref_action_dropout, 0)

    def forward(self, z, state, reference, *, noise=None):
        raw = super().forward(z, state, self.condition(reference)).view_as(reference)
        if self.c.actor_mode == "full_output":
            return raw if noise is None else raw + noise
        if noise is not None:
            raw = raw + noise / self.c.residual_limit
        return reference + self.c.residual_limit * raw.tanh()


class TwinQCritic(nn.Module):
    def __init__(self, c=DEFAULT):
        super().__init__()
        self.extra_state = RTC_LEAD * (c.action_dim + 1) if c.rtc else 0
        self.qs = nn.ModuleList(ChunkNet(c, 1, extra_state=self.extra_state) for _ in range(c.num_qs))

    def forward(self, z, state, action, pending=None):
        if self.extra_state:
            # The dashboard probe is captured on a first decision with no pending actions.
            queue = state.new_zeros(len(state), self.extra_state) if pending is None else pending.flatten(1)
            state = torch.cat((state, queue), dim=1)
        return torch.cat([q(z, state, action) for q in self.qs], dim=1)

    @torch.no_grad()
    def update_targets(self, online, tau):
        for target, source in zip(self.parameters(), online.parameters(), strict=True):
            target.lerp_(source, tau)
