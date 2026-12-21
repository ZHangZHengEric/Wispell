"""Spatial attention inside the visual DiT, at four-pixel resolution."""

import torch
from torch import nn
from torch.nn import functional as F


def tile_basis(analysis):
    """Initial 256 channels to sixteen 4x4 RGB patches in raster order."""
    if analysis.shape != (256, 3, 16, 16):
        raise ValueError("expected a 16x16 RGB patch analysis")
    return (
        (analysis.detach() * 8)
        .reshape(256, 3, 4, 4, 4, 4)
        .permute(2, 4, 1, 3, 5, 0)
        .reshape(768, 256)
    )


def windows(tokens, offset):
    """Shift by padding, never wrap the right border to the left border."""
    b, h, w, _, _, c = tokens.shape
    raster = tokens.transpose(2, 3).reshape(b, 4 * h, 4 * w, c)
    if offset:
        raster = F.pad(
            raster.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="replicate"
        ).permute(0, 2, 3, 1)
        h, w = h + 1, w + 1
    return raster.reshape(b, h, 4, w, 4, c).transpose(2, 3).reshape(-1, 16, c)


def restore(tokens, h, w, offset):
    c = tokens.shape[-1]
    rows, cols = h + int(offset), w + int(offset)
    x = tokens.reshape(-1, rows, cols, 4, 4, c)
    if offset:
        raster = x.transpose(2, 3).reshape(-1, 4 * rows, 4 * cols, c)
        x = raster[:, 2:-2, 2:-2].reshape(-1, h, 4, w, 4, c).transpose(2, 3)
    return x


class TileFFN(nn.Module):
    """Subdivide the current normalized hidden state, never the target.

    All tiles share the same attention and nonlinear transformation. The
    last sixteen features per tile come from the state half of the stream.
    """

    def __init__(self, analysis, *, offset):
        super().__init__()
        self.offset = offset
        self.read = nn.Linear(256, 768, bias=False)
        self.context = nn.Linear(256, 256, bias=False)
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.merge = nn.Linear(64, 64)
        self.feed = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 192), nn.GELU(), nn.Linear(192, 64)
        )
        self.write = nn.Linear(768, 256, bias=False)
        self.update = nn.Linear(256, 256, bias=False)
        xy = torch.cartesian_prod(torch.arange(4), torch.arange(4))
        delta = xy[:, None] - xy[None, :]
        self.register_buffer("index", (delta[..., 0] + 3) * 7 + delta[..., 1] + 3)
        self.relative = nn.Parameter(torch.zeros(4, 49))
        with torch.no_grad():
            basis = tile_basis(analysis)
            self.read.weight.copy_(basis)
            self.write.weight.copy_(basis.T)
            self.context.weight.mul_(0.1)
            self.feed[-1].weight.mul_(0.02)
            self.feed[-1].bias.zero_()
            coords = torch.arange(-3, 4)
            rel = torch.cartesian_prod(coords, coords).float()
            self.relative.copy_(
                -torch.tensor([0.0, 0.25, 0.5, 1.0])[:, None] * rel.square().sum(1)
            )

    def forward(self, x):
        b, f, h, w, _ = x.shape
        image, state = x.flatten(0, 1).chunk(2, -1)
        a = self.read(image).reshape(b * f, h, w, 4, 4, 48)
        z = self.context(state).reshape(b * f, h, w, 4, 4, 16)
        t = windows(torch.cat((a, z), -1), self.offset)
        q, k, v = self.qkv(self.norm(t)).reshape(-1, 16, 3, 4, 16).permute(
            2, 0, 3, 1, 4
        )
        bias = self.relative[:, self.index].to(q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = self.feed(t + self.merge(attn.transpose(1, 2).reshape_as(t)))
        y = restore(y, h, w, self.offset)
        spatial = self.write(y[..., :48].flatten(-3))
        features = self.update(y[..., 48:].flatten(-3))
        return torch.cat((spatial, features), -1).reshape_as(x)


def install_tiles(net):
    blocks = net.visual.head.core.blocks
    for i in (2, 6, 10):
        blocks[i].ffn = TileFFN(net.visual.analysis, offset=i != 6)
