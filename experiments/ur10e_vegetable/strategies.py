import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    @property
    def weight(self):
        # Upstream also reads projection.weight.dtype when constructing attention.
        return self.base.weight

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale

    @torch.no_grad()
    def merged(self):
        self.base.weight.add_((self.up.weight.float() @ self.down.weight.float()) * self.scale)
        return self.base


def configure(model, name, config):
    if name == "full":
        model.requires_grad_(requires_grad=True)
        return
    model.requires_grad_(requires_grad=False)
    for module in (model.action_in_proj, model.action_out_proj, model.time_mlp_in, model.time_mlp_out):
        module.requires_grad_(requires_grad=True)
    backbone = model.paligemma_with_expert
    if name == "action_expert":
        backbone.gemma_expert.model.requires_grad_(requires_grad=True)
    elif name == "lora_qv":
        for stack in (backbone.paligemma.language_model, backbone.gemma_expert.model):
            for layer in stack.layers:
                attention = layer.self_attn
                for key in ("q_proj", "v_proj"):
                    setattr(attention, key, LoRALinear(getattr(attention, key), config.rank, config.alpha))
    else:
        raise ValueError(name)


def merge_adapters(model):
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            model.set_submodule(name, module.merged())
