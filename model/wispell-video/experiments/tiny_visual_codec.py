"""Matched 2M codec family. A/B operate on independent frames, C learns adjacent pairs."""

import torch
from torch import nn
import torch.nn.functional as F
from wispell_video.continuous_codecs import Attn, LatentStats


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            *[
                op
                for _ in range(2)
                for op in (nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))
            ]
        )

    def forward(self, x):
        return x + self.net(x)


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attn(96)

    def forward(self, x):
        seq = self.attn(x.flatten(2).transpose(1, 2))
        return seq.transpose(1, 2).reshape_as(x)


def scale(a, b, up=False):
    resize = [nn.Upsample(scale_factor=2, mode="nearest")] if up else []
    return nn.Sequential(
        *resize, nn.Conv2d(a, b, 3, 1 if up else 2, 1), Block(b), Block(b)
    )


class TinyVisualCodec(nn.Module):
    explicit_frames = True

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.stride, c = {"A": (1, 32), "B": (1, 16), "C": (2, 32), "D": (1, 8)}[
            variant
        ]
        self.stats = LatentStats(c)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), Block(16), scale(16, 32), scale(32, 48)
        )
        self.single = nn.Conv2d(48, 64, 1)
        self.restore = nn.Conv2d(64, 48, 1)
        self.encoder = nn.Sequential(
            scale(64, 64),
            scale(64, 96),
            Spatial(),
            Block(96),
            Block(96),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            Spatial(),
            Block(96),
            Block(96),
            Block(96),
            scale(96, 64, True),
            scale(64, 64, True),
        )
        self.rgb = nn.Sequential(
            scale(48, 32, True),
            scale(32, 16, True),
            Block(16),
            nn.GroupNorm(8, 16),
            nn.SiLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        self.compress = nn.Conv2d(96, c, 1)
        self.expand = nn.Conv2d(c, 96, 1)
        if self.stride == 2:
            self.pair = nn.Conv2d(96, 64, 1)
            self.split = nn.Conv2d(64, 96, 1)

    def encode(self, x, state=None):
        n, f, _, h, w = x.shape
        if f not in (1, 4):
            raise ValueError("Expected one image or four video frames")
        x = F.pad(x.flatten(0, 1) - 0.5, (0, -w % 16, 0, -h % 16), mode="replicate")
        x = self.stem(x.contiguous(memory_format=torch.channels_last))
        if self.stride == 2 and f == 4:
            x = self.pair(x.unflatten(0, (-1, 2)).flatten(1, 2))
        else:
            x = self.single(x)
        z = self.compress(self.encoder(x))
        return z.movedim(1, -1).unflatten(0, (n, -1)), None

    def decode(self, z, size, state=None, *, frames):
        if frames not in (1, 4) or z.shape[1] != max(1, frames // self.stride):
            raise ValueError("Inconsistent time dimension")
        x = self.decoder(self.expand(z.flatten(0, 1).movedim(-1, 1)))
        if self.stride == 2 and frames == 4:
            x = self.split(x).unflatten(1, (2, 48)).flatten(0, 1)
        else:
            x = self.restore(x)
        y = self.rgb(x.contiguous(memory_format=torch.channels_last)).float() + 0.5
        return y.unflatten(0, (-1, frames))[..., : size[0], : size[1]], None

    def forward(self, x):
        z, _ = self.encode(x)
        return self.decode(z, x.shape[-2:], frames=x.shape[1])[0], z
