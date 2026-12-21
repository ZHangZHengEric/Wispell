"""Continuous 4096 + 4096 -> 4096 fusion for observed audiovisual blocks."""

import torch
from torch import nn
from torch.nn import functional as F


class DenseAV(nn.Module):
    """The shared token contains no integer addresses or reserved audio slots."""

    def __init__(self):
        super().__init__()
        self.audio_features = nn.Sequential(nn.Linear(2048, 4096, bias=False), nn.SiLU())
        self.encode = nn.Linear(8192, 4096, bias=False)
        self.picture = nn.Identity()
        self.sound = nn.Linear(4096, 2048, bias=False)

        # Start with overlapping continuous features. A local orthogonal
        # rotation spreads sound across every channel. All matrices are
        # independent dense parameters after this initialization.
        with torch.no_grad():
            rotation = torch.linalg.qr(torch.randn(32, 16)).Q
            mix = torch.block_diag(*([rotation] * 128))
            self.audio_features[0].weight.mul_(0.01)
            self.audio_features[0].weight[:2048].diagonal().add_(1)
            self.audio_features[0].weight[2048:].diagonal().sub_(1)
            # SiLU(x) - SiLU(-x) = x. The visual signal shares the same axes.
            self.encode.weight.mul_(0.01)
            self.encode.weight[:, :4096].diagonal().add_(1)
            self.encode.weight[:, 4096:6144].add_(mix)
            self.encode.weight[:, 6144:].sub_(mix)
            self.sound.weight.copy_(mix.T)
            self.sound.weight.add_(torch.randn_like(self.sound.weight), alpha=1e-4)

    def forward(self, visual, audio):
        audio = self.audio_features(audio)
        return self.encode(torch.cat((visual, audio), dim=-1)).float()


def spatial_shape(h, w):
    return (8, 16) if w >= h else (16, 8)


def resize(x, size):
    x = x.permute(0, 3, 1, 2).float()
    if any(out < src for out, src in zip(size, x.shape[-2:])):
        # Downsampling must not drop entire positions from the gradient.
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    else:
        x = F.interpolate(x, size=size, mode="nearest-exact")
    return x.permute(0, 2, 3, 1)


class ContinuousReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(256, 32, bias=False)

    def forward(self, compact):
        cells = self.proj(compact)
        return resize(cells, spatial_shape(*cells.shape[1:3])).flatten(1)


class ContinuousWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 256, bias=False)

    def forward(self, code, h, w):
        cells = code.reshape(len(code), *spatial_shape(h, w), 32)
        return self.proj(resize(cells, (h, w))).float()


def observe(net, z, prev, wave, valid, present):
    """Keep the existing motion representation only for silent rows."""
    from motion_condition import encode_motion

    if not present.any():
        return encode_motion(net, z, prev, present)
    residual = z[present] - prev[present].repeat(1, 1, 1, 4)
    visual = net.reader.av(net.compress(residual))
    audio = net.sound.encode_blocks(wave.masked_fill(~valid, 0))[0][present]
    joint = net.fusion(visual, audio)
    if present.all():
        return joint
    result = joint.new_empty(len(z), 4096)
    result[present] = joint
    result[~present] = encode_motion(net, z[~present], prev[~present], present[~present])
    return result


def layout(head, code, prev, present):
    from motion_condition import layout as motion_layout

    present = present.reshape(-1)
    if not present.any():
        return motion_layout(head, code, prev)
    delta = head.av_writer(code[present], *prev.shape[1:3])
    value = prev[present].repeat(1, 1, 1, 4) + head.expand(delta).float()
    if present.all():
        return value
    result = value.new_empty(len(prev), *value.shape[1:])
    result[present] = value
    result[~present] = motion_layout(head, code[~present], prev[~present])
    return result


def install(net):
    net.fusion = DenseAV()
    net.reader.av = ContinuousReader()
    net.visual.head.av_writer = ContinuousWriter()
    # The motion compressor already sorts its four-frame basis by frequency.
    # Start the two independent trainable projections as an approximate pair.
    with torch.no_grad():
        read = net.reader.av.proj.weight
        read.mul_(0.01)
        read.diagonal().add_(1.0)
        net.visual.head.av_writer.proj.weight.copy_(read.T)
