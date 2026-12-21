"""Layers that train several independent networks (members) in one batched forward pass.

Each parameter has a leading member dimension, and the input has the shape (members, batch, features). The members share
no parameters, and Adam updates each parameter separately, so training the ensemble on the sum of the member losses is the
same as training each member alone. A rollout of small networks is limited by the number of GPU kernel launches, not by
arithmetic, so 5 members cost about as much time as 1.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class EnsembleLinear(nn.Module):
    def __init__(self, members: int, n_in: int, n_out: int, bias: bool = True):
        super().__init__()
        bound = 1.0 / math.sqrt(n_in)  # the nn.Linear default
        self.weight = nn.Parameter(torch.empty(members, n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, n_out).uniform_(-bound, bound)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.bmm(x, self.weight)
        return out if self.bias is None else out + self.bias

    def member(self, m: int) -> nn.Linear:
        n_in, n_out = self.weight.shape[1:]
        layer = nn.Linear(n_in, n_out, bias=self.bias is not None)
        with torch.no_grad():
            layer.weight.copy_(self.weight[m].T)
            if self.bias is not None:
                layer.bias.copy_(self.bias[m, 0])
        return layer


def ensemble_mlp(members: int, n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    """2 hidden tanh layers, as one batched network for all members."""
    return nn.Sequential(EnsembleLinear(members, n_in, hidden), nn.Tanh(), EnsembleLinear(members, hidden, hidden),
                         nn.Tanh(), EnsembleLinear(members, hidden, n_out))


def member_mlp(mlp: nn.Sequential, m: int) -> nn.Sequential:
    """The plain nn.Sequential of member m."""
    return nn.Sequential(*[layer.member(m) if isinstance(layer, EnsembleLinear) else layer for layer in mlp])
