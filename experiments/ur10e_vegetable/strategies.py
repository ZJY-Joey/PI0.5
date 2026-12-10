from openpi.models_pytorch.lora import LoRALinear
from openpi.models_pytorch.lora import merge_adapters as merge_adapters


def configure(model, name, config):
    if name == "full":
        model.requires_grad_(requires_grad=True)
        return
    model.requires_grad_(requires_grad=False)
    for module in (model.action_in_proj, model.action_out_proj, model.time_mlp_in, model.time_mlp_out):
        module.requires_grad_(requires_grad=True)
    backbone = model.paligemma_with_expert
    if name == "lora_qv":
        for stack in (backbone.paligemma.language_model, backbone.gemma_expert.model):
            for layer in stack.layers:
                attention = layer.self_attn
                for key in ("q_proj", "v_proj"):
                    setattr(attention, key, LoRALinear(getattr(attention, key), config.rank, config.alpha))
    else:
        raise ValueError(name)
