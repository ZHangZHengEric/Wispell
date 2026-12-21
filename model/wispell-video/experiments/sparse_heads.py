"""A fixed-width condition carrying coefficient values and their locations.

Every pair consumes two coordinates. The decoder only uses the received token,
the grid size and past context. The selected addresses are discrete, while the
selected values are differentiable through the learned analysis transforms.
"""

import torch
from torch import nn
from torch.nn import functional as F

from lift_heads import LiftReader, LiftImage, lift_pair
from native_grid_dit import CellWriter


def group_count(cells):
    if not 1 <= cells <= 256:
        raise ValueError("Expected a grid of 1 to 256 cells")
    return 128 if cells <= 128 else 256


def addresses(groups, channel):
    # Permute location separately per channel. A busy cell can occupy slots
    # across many groups. The channel index alone disambiguates the location.
    group = torch.arange(groups, device=channel.device)[:, None]
    return (group + 37 * channel) % groups


def encode_pairs(z):
    n, h, w, channels = z.shape
    if channels != 256:
        raise ValueError("Expected 256 channels")
    groups = group_count(h * w)
    block = F.pad(z.float().reshape(n, h * w, channels), (0, 0, 0, groups - h * w))
    index = addresses(groups, torch.arange(channels, device=z.device))
    shuffled = block.gather(1, index.expand(n, -1, -1))
    selected = shuffled.abs().topk(2048 // groups, sorted=True).indices
    values = shuffled.gather(2, selected)
    # All 256 addresses have distinct, exact BF16 representations.
    locations = (selected.float() - 128) / 512
    pairs = torch.stack((values, locations), -1).transpose(1, 2)
    # For AV, retain the highest half of the ranked pairs in each group.
    return pairs.reshape(n, 2, 128, 16).transpose(1, 2).reshape(n, 4096)


def decode_pairs(code, h, w):
    n = code.shape[0]
    groups = group_count(h * w)
    pairs = (
        code.float().reshape(n, 128, 2, 16).transpose(1, 2).reshape(n, -1, groups, 2)
    )
    values, loc = pairs.transpose(1, 2).unbind(-1)
    channel = (loc * 512 + 128).round().clamp(0, 255).long()
    cell = addresses(groups, channel)
    indices = (cell * 256 + channel).flatten(1)
    out = values.new_zeros(n, groups * 256)
    out.scatter_add_(1, indices, values.flatten(1))
    return out[:, : h * w * 256].reshape(n, h, w, 256)


class PairImage(LiftImage):
    def forward(self, z):
        return encode_pairs(F.linear(self.context(z), self.weight))


class PairReader(LiftReader):
    def __init__(self):
        super().__init__()
        self.image_in = PairImage()

    def forward(self, z):
        return encode_pairs(self.proj(self.context(z)))


class PairWriter(CellWriter):
    def forward(self, x, h, w):
        return self.proj(decode_pairs(x, h, w)).float()


class PairAV(nn.Module):
    """Trainable gains on values. Preserve addresses exactly and pad missing pairs."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(8))

    def forward(self, x):
        value, location = x.unflatten(-1, (8, 2)).unbind(-1)
        pairs = torch.stack((value * self.gain, location), -1).flatten(-2)
        return F.pad(pairs, (0, 16))


@torch.no_grad()
def install_pairs(net):
    head = net.visual.head
    basis = net.reader.image_in.weight.detach().clone()
    net.reader = PairReader()
    net.reader.image_in.weight.copy_(basis)
    head.writer = PairWriter()
    head.pair_image = True
    net.fusion.expand = PairAV()
    # A retained anchor coefficient participates in four frames.
    read, write = lift_pair(basis)
    anchor = torch.tensor([2, 2, 1, 2, 1, 2, 1, 2]).repeat(32)
    net.compress.weight.copy_(read * anchor[:, None])
    head.expand.weight.copy_(write / anchor)
    if any(not p.requires_grad for p in net.parameters()):
        raise ValueError("All media parameters must be trainable")
