"""Full attention over depth, independent at each batch and sequence position."""

import torch
from torch import nn


class DepthRead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.norm = nn.RMSNorm(width)

    def forward(self, sources):
        values = torch.stack(sources)
        keys = self.norm(values)
        scores = torch.einsum("sbtw,w->sbt", keys, self.query.to(keys.dtype))
        weights = scores.float().softmax(dim=0)
        result = (values * weights.to(values.dtype).unsqueeze(-1)).sum(dim=0)
        return result, weights


class AttentionResiduals(nn.Module):
    """Read embedding and previous attention/FFN updates; the first read is the input."""

    def __init__(self, width, depth):
        super().__init__()
        self.reads = nn.ModuleList(DepthRead(width) for _ in range(2 * depth))

    def forward(self, x, layers, rotary, cache=None, *, trace=None):
        sources = [x]
        updated = []
        for index, layer in enumerate(layers):
            past = None if cache is None else cache[index]
            update, kv = layer.attention_update(x, past, rotary)
            updated.append(kv)
            sources.append(update)
            x, weights = self.reads[2 * index](sources)
            if trace is not None:
                trace.append(weights.detach())
            sources.append(layer.mlp(layer.expert_norm(x)))
            x, weights = self.reads[2 * index + 1](sources)
            if trace is not None:
                trace.append(weights.detach())
        return x, updated
