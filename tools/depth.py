"""Repeat a Native stack without duplicating parameters or tying KV state."""
from dataclasses import dataclass
from itertools import chain, repeat
from math import sqrt

import torch
from model import ModelConfig
from torch import nn


@dataclass
class LoopConfig(ModelConfig):
    # n_layer counts physical blocks, never cache entries.
    passes: int = 2


class RepeatedStack(nn.Module):
    """Iteration follows execution order; children and state_dict are physical."""
    def __init__(self, blocks, passes):
        super().__init__()
        self.passes = passes
        for i, block in enumerate(blocks):
            self.add_module(str(i), block)

    def __len__(self):
        return len(self._modules) * self.passes

    def __iter__(self):
        return chain.from_iterable(repeat(self._modules.values(), self.passes))

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return self._modules[str(index % len(self._modules))]


def install(model):
    """Apply once at construction, before loading weights or creating an optimizer."""
    passes = getattr(model.cfg, "passes", 1)
    if passes == 1:
        return model
    if not isinstance(model.blocks, nn.ModuleList):
        raise TypeError("Expected a fresh Native decoder")
    # Native initializes residual projections at std 0.02/sqrt(2*n_layer).
    # Match the depth of the unrolled control without materializing its weights.
    with torch.no_grad():
        for block in model.blocks:
            block.attn.o_proj.weight.div_(sqrt(passes))
            block.mlp.down.weight.div_(sqrt(passes))
    model.blocks = RepeatedStack(model.blocks, passes)
    return model
