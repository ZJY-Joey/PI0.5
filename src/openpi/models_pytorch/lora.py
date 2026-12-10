import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        options = {"device": base.weight.device, "dtype": torch.float32, "bias": False}
        self.down = nn.Linear(base.in_features, rank, **options)
        self.up = nn.Linear(rank, base.out_features, **options)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        base = self.base(x)
        update = self.up(self.down(self.dropout(x).to(self.down.weight.dtype))) * self.scale
        return base + update.to(base.dtype)

    @torch.no_grad()
    def merged(self):
        self.base.weight.add_((self.up.weight.float() @ self.down.weight.float()) * self.scale)
        return self.base


def merge_adapters(model: nn.Module) -> None:
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            model.set_submodule(name, module.merged())
