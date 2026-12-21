"""Allocate separate spatial and motion coordinates within the original 4096."""

import torch
from torch import nn

from image_projection import Aligned
from native_grid_dit import CellReader
from structured_media import spatial_basis


def lift_pair(basis):
    """Initialise two independent dense layers. Frame 1 is the only anchor.

    Each group of eight transmits five new anchor frequencies and three
    differences, one per other frame. Incomplete prefixes can still be used.
    """
    read = basis.new_zeros(256, 4, 256)
    write = torch.zeros_like(read)
    counts = [0] * 4
    for i, f in enumerate([1, 1, 3, 1, 0, 1, 2, 1] * 32):
        row = basis[counts[f]]
        counts[f] += 1
        read[i, f] = row
        if f == 1:
            write[i] = row
        else:
            read[i, 1] = -row
            write[i, f] = row
    return read.flatten(1), write.flatten(1).T.contiguous()


class Neighbourhood(nn.Module):
    """Mix adjacent cells before rate limiting. Never mix different samples."""

    def __init__(self):
        super().__init__()
        self.adapt = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(128, 256, 1, bias=False),
        )
        with torch.no_grad():
            self.adapt[-1].weight.mul_(0.02)

    def forward(self, z):
        y = self.adapt(z.permute(0, 3, 1, 2) / 0.08)
        return z + 0.08 * y.permute(0, 2, 3, 1).float()


class LiftImage(Aligned):
    def __init__(self):
        super().__init__(4096)
        self.context = Neighbourhood()

    def forward(self, z):
        return super().forward(self.context(z))


class LiftReader(CellReader):
    def __init__(self):
        super().__init__(LiftImage(), balanced=True)
        self.context = Neighbourhood()

    def forward(self, z):
        return super().forward(self.context(z))


@torch.no_grad()
def install_lift(net):
    head = net.visual.head
    # The history cache builds keys and values only. Each block has its own reader.
    del head.core.memory.query, head.core.memory.output
    head.core.motion = nn.Linear(256, 256, bias=False)
    nn.init.eye_(head.core.motion.weight)
    net.reader = LiftReader()
    # Undo only the initial orthogonal rotations, without fitting to any data.
    # The two directions remain independent and trainable from the first update.
    basis = spatial_basis().flatten(1) @ net.visual.analysis.flatten(1).T * 8
    read, write = lift_pair(basis)
    net.compress.weight.copy_(read)
    head.expand.weight.copy_(write)
    net.reader.image_in.weight.copy_(basis)
    head.image_out.weight.copy_(basis)
    frozen = [k for k, p in net.named_parameters() if not p.requires_grad]
    if frozen:
        raise ValueError(f"Unexpected frozen weights: {frozen}")
