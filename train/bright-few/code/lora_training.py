"""Low-rank optical adaptation, folded into ordinary DINO weights on export."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = 2.0

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def install_lora(model, rank=8, layers=8):
    model.dino.requires_grad_(False)
    if model.foundation == 'v2':
        for layer in model.dino.encoder.layer[-layers:]:
            attention = layer.attention
            for name in ('q_proj', 'v_proj'):
                setattr(attention, name, LowRankLinear(getattr(attention, name), rank))
    else:
        for layer in model.dino.model.layer[-layers:]:
            for name in ('q_proj', 'v_proj'):
                setattr(layer.attention, name, LowRankLinear(getattr(layer.attention, name), rank))
    # The existing forward path now records gradients through the adapted blocks.
    model.tune_dino = layers


def install_sar_lora(model, rank=8, layers=24):
    model.sdino.requires_grad_(False)
    for layer in model.sdino.model.layer[-layers:]:
        for name in ('q_proj', 'v_proj'):
            setattr(layer.attention, name, LowRankLinear(getattr(layer.attention, name), rank))
    model.tune_sar_dino = layers


def fold_lora_state(model, state):
    """Export standard Linear tensors; inference needs no adapter implementation."""
    for name, module in model.named_modules():
        if not isinstance(module, LowRankLinear):
            continue
        prefix = name + '.'
        a = state.pop(prefix + 'lora_a')
        b = state.pop(prefix + 'lora_b')
        state[prefix + 'weight'] = state.pop(prefix + 'base.weight') + (b @ a) * module.scale
        if module.base.bias is not None:
            state[prefix + 'bias'] = state.pop(prefix + 'base.bias')
    return state
