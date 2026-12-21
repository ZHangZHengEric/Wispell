"""Per-frame fully connected compression and a single native-grid DiT endpoint."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from head_factorial_models import DiTBlock, ImageReferenceMemory, planes, grid
from train_joint_velocity import rgb


def frame_matrix():
    # Position 4*c+f starts on channel c of frame f. All 1024 inputs are
    # trainable afterwards. Interleave so truncation treats all frames equally.
    return torch.eye(1024).view(4, 256, 1024)[:, :64].transpose(0, 1).reshape(256, 1024)


def native_history(previous, spatial_prefix):
    if spatial_prefix is not None:
        return spatial_prefix[:-1], len(spatial_prefix) - len(previous)
    frames = rgb(previous) - 0.5
    h, w = frames.shape[-2:]
    padded = F.pad(frames, (0, -w % 16, 0, -h % 16), mode="replicate")
    tokens = F.pixel_unshuffle(padded, 16).permute(0, 2, 3, 1)
    return tokens.unflatten(0, (-1, 4)).movedim(1, -2)[:-1].bfloat16(), 0


class CellReader(nn.Module):
    def __init__(self, image_in, balanced=False):
        super().__init__()
        self.image_in = image_in
        self.balanced = balanced
        self.proj = nn.Linear(256, 256, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, z):
        # Preserve complete channel planes first. Put the first 2048
        # coefficients on the coordinates available for both AV and silent.
        n, h, w, _ = z.shape
        if h * w > 512:
            raise ValueError("Native grid experiment expects at most 512 cells")
        x = self.proj(z).permute(0, 3, 1, 2)
        if self.balanced:
            # Spend four adjacent coordinates on the same cell and channel.
            # Both 2048 and 4096 end exactly on a complete four-frame group.
            x = x.unflatten(1, (64, 4)).movedim(2, -1)
        x = x.flatten(1)[:, :4096]
        x = F.pad(x, (0, 4096 - x.size(1)))
        return x.view(n, 2, 128, 16).transpose(1, 2).reshape(n, 4096).float()


class CellWriter(nn.Module):
    def __init__(self, balanced=False):
        super().__init__()
        self.balanced = balanced
        self.proj = nn.Linear(256, 256, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x, h, w):
        z = x.reshape(-1, 128, 2, 16).transpose(1, 2).flatten(1)
        z = F.pad(z, (0, h * w * 256 - 4096))
        if self.balanced:
            z = z.reshape(-1, 64, h, w, 4).movedim(-1, 2)
        z = z.reshape(-1, 256, h, w)
        return self.proj(z.permute(0, 2, 3, 1)).float()


def read_condition(block, state, layout, cond, xy):
    """First block only. Queries carry state, keys and values carry spatial information."""
    b, f, h, w, d = state.shape
    attn = block.space

    def heads(x):
        return x.reshape(b * f, h * w, attn.heads, 64).transpose(1, 2)

    shift, scale = (cond + block.modulation).unbind(1)
    y = (
        block.norm(state) * (1 + scale[:, None, None, None])
        + shift[:, None, None, None]
    )
    weights = attn.qkv.weight.chunk(3)
    bias = attn.qkv.bias.chunk(3)
    q = heads(F.linear(y, weights[0], bias[0]))
    k = heads(F.linear(block.norm(layout), weights[1], bias[1]))
    # Retain absolute magnitude in values. A position prior favours the matching
    # cell, but there is no direct connection from the layout to the output.
    v = heads(F.linear(layout, weights[2], bias[2]))
    coords = xy.flatten(0, 1).float()
    prior = -4.0 * (coords[:, None] - coords[None, :]).square().sum(-1)
    read = F.scaled_dot_product_attention(q, k, v, attn_mask=prior.to(q.dtype))
    out = state + attn.out(read.transpose(1, 2).reshape_as(state))
    return out + block.ffn(block.norm(out))


class GridDiT(nn.Module):
    """Only the final transformer stream is decoded. Separate state and condition inputs."""

    def __init__(self, memory, separate_tokens=False):
        super().__init__()
        self.separate_tokens = separate_tokens
        self.memory = memory
        self.patch = nn.Conv2d(256, 256, 1, bias=False)
        self.global_code = nn.Linear(4096, 512)
        self.time = nn.Sequential(nn.Linear(64, 512), nn.SiLU(), nn.Linear(512, 512))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(512, 1024))
        self.blocks = nn.ModuleList(DiTBlock(512, 1024, i % 4 == 3) for i in range(12))
        self.output = nn.Linear(512, 256, bias=False)
        self.phase = nn.Parameter(torch.randn(4, 256) * 0.03)
        self.register_buffer(
            "freq", torch.exp(-math.log(10000) * torch.arange(32) / 32)
        )
        with torch.no_grad():
            nn.init.eye_(self.output.weight)
            for block in self.blocks:
                for layer in (
                    block.space.out,
                    block.ffn[-1],
                    *([block.time.out] if block.time is not None else []),
                ):
                    layer.weight.mul_(0.02)
                    layer.bias.zero_()

            if separate_tokens:
                # No initialized projection from condition channels to the target.
                nn.init.zeros_(self.output.weight)
                self.blocks[0].space.out.weight.mul_(50.0)

    def prepare(self, hidden, history, *, memory=None):
        if memory is None and self.memory is not None:
            memory = self.memory.prepare(history, video_start=0)
        return (memory, hidden)

    def prepare_image(self, hidden, height, width, reference_grids=()):
        memory = None
        if reference_grids and self.memory is not None:
            seq = []
            for z in reference_grids:
                z = F.interpolate(
                    z.permute(0, 3, 1, 2), (height, width), mode="nearest"
                ).permute(0, 2, 3, 1)
                seq.append(F.pad(z / 0.08, (0, 256)))
            memory = ImageReferenceMemory(
                self.memory.prepare(reference_grids, single_frame=True),
                torch.stack(seq, dim=3),
            )
        return (memory, hidden)

    def forward(self, ctx, spatial, state, t):
        memory, hid = ctx
        b, h, w, c = state.shape
        frames = c // 256

        def unpack(x):
            return x.permute(0, 2, 3, 1).unflatten(0, (b, frames))

        xy = torch.stack(
            torch.meshgrid(
                torch.arange(h, device=t.device),
                torch.arange(w, device=t.device),
                indexing="ij",
            ),
            -1,
        )
        angle = xy[..., None] * self.freq
        pos = torch.cat((angle.sin(), angle.cos()), -1).flatten(-2).repeat(1, 1, 2)
        noisy = unpack(self.patch(planes(state) / 0.08))
        noise_features = noisy + self.phase[:frames, None, None] + 0.05 * pos
        features = unpack(planes(spatial)) / 0.08
        if self.separate_tokens:
            x = torch.cat((torch.zeros_like(features), noise_features), -1).contiguous()
            location = self.phase[:frames, None, None] + 0.05 * pos
            layout = torch.cat((features, location.expand_as(features)), -1)
        else:
            x = torch.cat((features, noise_features), -1).contiguous()
        phase = t[:, None] * 1000 * self.freq
        cond = self.mod(
            self.global_code(hid) + self.time(torch.cat((phase.cos(), phase.sin()), -1))
        ).view(b, 2, -1)
        for i, block in enumerate(self.blocks):
            if self.separate_tokens and i == 0:
                x = read_condition(block, x, layout, cond, xy)
            else:
                x = block(x, cond, memory)
        y = self.output(x).float() * 0.08
        return grid(y.flatten(0, 1).permute(0, 3, 1, 2), frames)


def install(net, balanced=False, separate_tokens=False):
    head = net.visual.head
    with torch.no_grad():
        w = frame_matrix()
        net.compress.weight.copy_(w)
        head.expand.weight.copy_(w.T)
    net.reader = CellReader(net.reader.image_in, balanced)
    net.visual_history = native_history
    head.writer = CellWriter(balanced)
    head.core = GridDiT(head.core.memory, separate_tokens=separate_tokens)
    head.full_condition = True
