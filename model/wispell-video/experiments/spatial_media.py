"""Adaptive spatial compression and expansion for a single 2048-wide token."""

import torch
from torch import nn
from learned_media import FrameField, LearnedMedia


class RegionRead(nn.Module):
    """16 slots with 8 heads each. Each head sees the entire input grid."""

    def __init__(self, width=2048):
        super().__init__()
        self.proj = nn.Linear(256, 512, bias=False)
        self.block = nn.TransformerEncoderLayer(
            512, 8, 1024, dropout=0.0, batch_first=True, norm_first=True
        )
        self.keys = nn.Linear(512, 8 * 16, bias=False)
        self.query = nn.Parameter(torch.randn(16, 8, 16) * 0.02)
        self.value = nn.Linear(512, width // 16, bias=False)
        self.slot = width // 128
        self.mix = nn.Linear(width // 16, width // 16, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.01))
        with torch.no_grad():
            self.proj.weight.mul_(0.01).add_(torch.eye(256).repeat(2, 1))
            self.value.weight.mul_(0.01).add_(torch.eye(self.slot, 512).repeat(8, 1))
            self.mix.weight.mul_(0.01).add_(torch.eye(width // 16))

    def forward(self, z):
        b, h, w, _ = z.shape
        x = self.proj(z.flatten(1, 2))
        x = x + self.scale * (self.block(x) - x)
        k = self.keys(x).view(b, h * w, 8, 16)
        logits = torch.einsum("bnhd,qhd->bqhn", k, self.query) * 0.25
        attn = (logits.float() + bias(h, w, x.device)).softmax(-1)
        v = self.value(x).view(b, h * w, 8, self.slot)
        return (
            self.mix(torch.einsum("bqhn,bnhd->bqhd", attn, v).flatten(2))
            .flatten(1)
            .float()
        )


def bias(h, w, device):
    # The head offsets tile each region. Use portrait-aware anchor locations.
    a, b = (2, 4) if w >= h else (4, 2)

    def coords(y, x):
        return (
            torch.stack(
                torch.meshgrid(
                    torch.arange(y, device=device),
                    torch.arange(x, device=device),
                    indexing="ij",
                ),
                -1,
            )
            .reshape(-1, 2)
            .float()
        )

    scale = torch.tensor([a, b], device=device)
    anchors = (coords(4, 4)[:, None] + (coords(a, b)[None] + 0.5) / scale) / 4
    size = torch.tensor([h, w], device=device)
    return -2 * ((anchors[:, :, None] * size - (coords(h, w) + 0.5)) ** 2).sum(-1)


class RegionWrite(nn.Module):
    def __init__(self, width=2048):
        super().__init__()
        self.slot = width // 128
        self.mix = nn.Linear(width // 16, width // 16, bias=False)
        self.q = nn.Linear(2, 16)
        self.k = nn.Linear(self.slot, 16)
        self.value = nn.Linear(self.slot, 256, bias=False)
        self.block = nn.TransformerEncoderLayer(
            256, 8, 512, dropout=0.0, batch_first=True, norm_first=True
        )
        self.scale = nn.Parameter(torch.tensor(0.01))
        with torch.no_grad():
            self.mix.weight.mul_(0.01).add_(torch.eye(width // 16))
            self.value.weight.mul_(0.01).add_(torch.eye(256, self.slot))

    def forward(self, hid, h, w):
        slots = self.mix(hid.reshape(len(hid), 16, 8 * self.slot)).reshape(
            len(hid), 128, self.slot
        )
        xy = torch.stack(
            torch.meshgrid(
                torch.linspace(-1, 1, h, device=hid.device),
                torch.linspace(-1, 1, w, device=hid.device),
                indexing="ij",
            ),
            -1,
        )
        logits = self.q(xy.flatten(0, 1)) @ self.k(slots).transpose(1, 2) * 0.25
        p = (logits.float() + bias(h, w, hid.device).flatten(0, 1).T).softmax(-1)
        x = self.value(p @ slots)
        return (
            (x + self.scale * (self.block(x) - x)).reshape(len(hid), h, w, 256).float()
        )


class SpatialField(FrameField):
    def prepare(self, hidden, history, *, memory=None):
        if not hasattr(self, "writer"):
            return super().prepare(hidden, history, memory=memory)
        prev = history[-1][..., -256:].float()
        base = self.expand(self.writer(hidden, *prev.shape[1:3])).float() + prev.repeat(
            1, 1, 1, 4
        )
        return self.core.prepare(hidden, history, memory=memory), base

    def prepare_image(self, hidden, height, width, reference_grids=()):
        if not hasattr(self, "writer"):
            return super().prepare_image(hidden, height, width, reference_grids)
        return self.core.prepare_image(
            hidden, height, width, reference_grids
        ), self.writer(hidden, height, width)


class SpatialMedia(LearnedMedia):
    field_type = SpatialField

    def __init__(self, *, attention_residuals=True):
        super().__init__(attention_residuals=attention_residuals)
        self.reader = RegionRead()
        self.visual.head.writer = RegionWrite()

    def observed(self, kind, x, wave, valid):
        if kind == "music" or not hasattr(self, "reader"):
            return super().observed(kind, x, wave, valid)
        if kind == "image":
            code = self.reader(self.visual.encode_target_grid(x).float())
            return code, code.new_zeros(len(code), dtype=torch.long)
        z = self.visual.encode(x[1:])
        prev = self.visual.encode(x[:-1, -1:]).repeat(1, 1, 1, 4)
        compact = self.compress(z - prev).float()
        present = valid.reshape(len(compact), -1).any(-1)
        if getattr(self.reader, "needs_audio_mask", False):
            code = self.reader(compact, present)
        else:
            code = self.reader(compact)
        if present.any():
            audio = self.sound.encode_blocks(wave.masked_fill(~valid, 0))[0]
            code = torch.where(present[:, None], self.fusion(code, audio), code)
        return code, 1 + present.long()
