"""Continuous 4000-sample audio blocks with energy-selected frequency groups."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def dct(x):
    n = x.shape[-1]
    p = torch.arange(n, device=x.device) * (-math.pi / (2 * n))
    f = torch.fft.rfft(torch.cat([x.float(), x.flip(-1).float()], -1))
    return (f[..., :n] * torch.polar(torch.ones_like(p), p)).real / math.sqrt(2 * n)


def idct(x):
    n = x.shape[-1]
    p = torch.arange(n, device=x.device) * (math.pi / (2 * n))
    f = x.float() * torch.polar(torch.ones_like(p), p) * math.sqrt(2 * n)
    return torch.fft.irfft(F.pad(f, (0, 1)), n=2 * n)[..., :n]


def pack(x, width, group):
    bands = x.unflatten(-1, (-1, group))
    count = (width - bands.shape[-2]) // group
    idx = bands.square().sum(-1).topk(count).indices.sort(-1).values
    scale = x.square().mean(-1, keepdim=True).clamp_min(1e-16).sqrt()
    mask = torch.zeros_like(bands[..., 0]).scatter_(-1, idx, 1.0) * scale
    vals = bands.gather(-2, idx[..., None].expand(*idx.shape, group))
    joined = torch.cat((mask, vals.flatten(-2)), -1)
    return F.pad(joined, (0, width - joined.size(-1)))


def unpack(token, group):
    size = 4000 // group
    count = (token.size(-1) - size) // group
    idx = token[..., :size].topk(count).indices.sort(-1).values
    vals = token[..., size : size + count * group].unflatten(-1, (count, group))
    return (
        token.new_zeros(*idx.shape[:-1], size, group)
        .scatter_(-2, idx[..., None].expand_as(vals), vals)
        .flatten(-2)
    )


class SpectralSound(nn.Module):
    """Fixed addresses per observation, trainable gains shared by AV and music."""

    def __init__(self):
        super().__init__()
        self.analysis = nn.Parameter(torch.ones(4000))
        self.synthesis = nn.Parameter(torch.ones(4000))

    def encode_blocks(self, wave, width=2048):
        x = wave.float().unflatten(1, (-1, 4000))
        return pack(dct(x) * self.analysis, width, 32)

    encode_condition = encode_blocks

    def decode_blocks(self, condition):
        return idct(unpack(condition.float(), 32) * self.synthesis).flatten(1)

    def forward(self, wave):
        return self.decode_blocks(self.encode_blocks(wave)), (None, None)
