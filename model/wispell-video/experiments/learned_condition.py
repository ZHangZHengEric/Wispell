"""Learn the spatial projection itself. No coordinate payload or discrete search."""

import torch
from torch import nn

from dense_av import DenseAV
from lift_heads import Neighbourhood


class SpatialMap(nn.Module):
    """Trainable continuous position kernels, initially an orthogonal pair."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.eye(128))
        self.frequency = nn.Parameter(torch.arange(128).float())
        self.phase = nn.Parameter(torch.zeros(128))

    def forward(self, h, w):
        count = h * w
        length = max(count, 128)
        slots = torch.arange(count, device=self.mix.device, dtype=torch.float)
        # Orthogonal columns for small grids and rows for large ones.
        angles = self.frequency[:, None] * ((slots + 0.5) * (torch.pi / length))
        kernels = torch.cos(angles + self.phase[:, None])
        scale = kernels.new_full((128, 1), (2 / length) ** 0.5)
        scale[0] = length**-0.5
        return self.mix @ (kernels * scale)


class LearnRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = Neighbourhood()
        self.proj = nn.Linear(256, 32, bias=False)
        self.space = SpatialMap()

    def forward(self, z):
        h, w = z.shape[1:3]
        features = self.proj(self.context(z)).flatten(1, 2)
        return (self.space(h, w) @ features).flatten(1).float()


class LearnWrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.space = SpatialMap()
        self.proj = nn.Linear(32, 256, bias=False)

    def forward(self, code, h, w):
        cells = self.space(h, w).T @ code.reshape(len(code), 128, 32)
        return self.proj(cells).reshape(len(code), h, w, 256).float()


@torch.no_grad()
def install(net):
    head = net.visual.head
    basis = net.reader.image_in.weight
    net.reader = LearnRead()
    net.reader.image_in = LearnRead()
    head.writer = LearnWrite()
    head.image_out = LearnWrite()
    head.learned_image = True
    # A paired initial orientation only. No frozen basis or masked weights.
    net.reader.image_in.proj.weight.mul_(0.02).add_(basis[:32])
    net.reader.proj.weight.mul_(0.02).add_(torch.eye(32, 256))
    head.image_out.proj.weight.copy_(net.reader.image_in.proj.weight.T)
    head.writer.proj.weight.copy_(net.reader.proj.weight.T)
    net.fusion = DenseAV()
    net.audio_in = nn.Linear(2048, 4096, bias=False)
    net.audio_out = nn.Linear(4096, 2048, bias=False)
    nn.init.orthogonal_(net.audio_in.weight)
    net.audio_out.weight.copy_(net.audio_in.weight.T)
