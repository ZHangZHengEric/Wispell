"""Sparse coordinates with a shared amplitude for weaker signed coefficients.

Each group uses a fixed number of scalars. Strong coefficients have an
individual amplitude. A tail has signed addresses and one least-squares
gain multiplying a fixed decreasing template. No support mask is sent
separately. Sorting is discrete, as for the ordinary pair projection.
"""

import torch
from torch import nn
from torch.nn import functional as F
from sparse_heads import addresses, group_count


def allocation(width):
    # Two scalars per strong coefficient. One gain per run of weak ones.
    return {8: (1, (5,)), 16: (2, (4, 6)), 32: (3, (5, 8, 10))}[width]


def template(start, count, device):
    ranks = torch.arange(start, start + count, device=device).float() + 1
    return (start + 1) / ranks


def send(z, budget):
    n, h, w, d = z.shape
    if d != 256 or budget not in (2048, 4096):
        raise ValueError("expected 256 channels and a 2048 or 4096 budget")
    groups = group_count(h * w)
    strong, tails = allocation(budget // groups)
    x = F.pad(z.float().flatten(1, 2), (0, 0, 0, groups - h * w))
    ix = addresses(groups, torch.arange(d, device=z.device))
    x = x.gather(1, ix.expand(n, -1, -1))
    order = x.abs().topk(strong + sum(tails), sorted=True).indices
    values = x.gather(2, order)
    # ±1 through ±256 are exactly representable as BF16. Zero means absent.
    addr = values.sign() * (order.float() + 1) / 1024
    fields = [values[..., :strong].abs(), addr[..., :strong]]
    start = strong
    for count in tails:
        stop = start + count
        y = values[..., start:stop].abs()
        shape = template(start, count, z.device) * (y > 0)
        gain = (shape * y).sum(-1, keepdim=True) / shape.square().sum(
            -1, keepdim=True
        ).clamp_min(1e-12)
        fields.extend([gain, addr[..., start:stop]])
        start = stop
    return torch.cat(fields, -1).reshape(n, budget)


def receive(code, h, w):
    groups = group_count(h * w)
    n, budget = code.shape
    if budget not in (2048, 4096):
        raise ValueError("invalid budget")
    strong, tails = allocation(budget // groups)
    fields = code.float().reshape(n, groups, -1)
    amplitudes = [fields[..., :strong]]
    locations = [fields[..., strong : 2 * strong]]
    start, cursor = strong, 2 * strong
    for count in tails:
        amplitudes.append(
            fields[..., cursor : cursor + 1] * template(start, count, code.device)
        )
        locations.append(fields[..., cursor + 1 : cursor + 1 + count])
        cursor += count + 1
        start += count
    indices = (torch.cat(locations, -1) * 1024).round().clamp(-256, 256)
    values = torch.cat(amplitudes, -1) * indices.sign()
    ch = (indices.abs().long() - 1).clamp_min(0)
    flat = addresses(groups, ch) * 256 + ch
    out = values.new_zeros(n, groups * 256)
    out.scatter_add_(1, flat.flatten(1), values.flatten(1))
    return out[:, : h * w * 256].reshape(n, h, w, 256)


def _visual_copy(short, long, present, *, decoded):
    short = F.pad(short.reshape(-1, 128, 16), (0, 16), value=-1 if decoded else 0)
    return torch.where(present[:, None], short.flatten(1), long)


def fit_trajectory(shift):
    """Least squares on *motion vectors*, in quarter-pixel endpoint units."""
    times = shift.new_tensor([1, 2, 3, 4]).view(1, 4, 1, 1, 1)
    return ((shift.float() * times).sum(1) * (16 / 30)).round().clamp(-60, 60)


def trajectory_shifts(endpoint):
    times = endpoint.new_tensor([1, 2, 3, 4]).view(1, 4, 1, 1, 1)
    return (endpoint.float()[:, None] * times / 16).round()


def pack_shift(code, shift, present, *, trajectory=False):
    """Charge the displacement field to the weakest ranks of each group."""
    n, h, w = len(code), *shift.shape[-2:]
    groups = group_count(h * w)
    expected = (n, 2, h, w) if trajectory else (n, 4, 2, h, w)
    if shift.shape != expected or 8 * h * w + 1 >= 2048:
        raise ValueError("invalid rank motion allocation")
    # In plain mode the first scalar is a nonnegative magnitude. A negative
    # marker replaces one coordinate only for compensated blocks.
    marker = -0.25 if trajectory else -0.5
    header = torch.cat((code.new_full((n, 1), marker), shift.flatten(1) / 128), 1)

    def insert(data):
        by_rank = data.reshape(n, groups, -1).transpose(1, 2).flatten(1)
        return torch.cat((header, by_rank[:, : -header.shape[1]]), 1)

    short = code.reshape(n, 128, 32)[:, :, :16].flatten(1)
    return _visual_copy(insert(short), insert(code), present, decoded=False)


def unpack_shift(code, h, w, *, allow_trajectory=False):
    """Recover both tensors using only the visual copy of the received token."""
    n = len(code)
    groups = group_count(h * w)
    charge = 8 * h * w + 1
    if charge >= 2048:
        raise ValueError("invalid rank motion allocation")
    av = code[:, -1] == -1
    moved = code[:, :1] < 0
    short = code.reshape(n, 128, 32)[:, :, :16].flatten(1)
    payload = torch.where(av[:, None], short, code[:, :2048])
    shift = torch.where(moved, payload[:, 1:charge], 0.0)
    shift = (shift * 128).round().clamp(-15, 15).reshape(n, 4, 2, h, w)

    def remove(data, charge):
        flat = F.pad(data[:, charge:], (0, charge))
        return flat.reshape(n, -1, groups).transpose(1, 2).flatten(1)

    restored = _visual_copy(remove(short, charge), remove(code, charge), av, decoded=True)
    if allow_trajectory:
        linear = code[:, :1] == -0.25
        cost = 2 * h * w + 1
        endpoint = (payload[:, 1:cost] * 128).round().clamp(-60, 60)
        estimated = trajectory_shifts(endpoint.reshape(n, 2, h, w))
        shift = torch.where(linear[:, :, None, None, None], estimated, shift)
        compact = _visual_copy(remove(short, cost), remove(code, cost), av, decoded=True)
        restored = torch.where(linear, compact, restored)
    return torch.where(moved, restored, code), shift


class RankImage(nn.Module):
    def __init__(self, image):
        super().__init__()
        self.context = image.context
        self.weight = image.weight

    def forward(self, z):
        x = F.linear(self.context(z), self.weight)
        return send(x, 4096).bfloat16().float()


class RankReader(nn.Module):
    needs_audio_mask = True

    def __init__(self, reader):
        super().__init__()
        self.proj = reader.proj
        self.context = reader.context
        self.image_in = RankImage(reader.image_in)

    def forward(self, z, present):
        x = self.proj(self.context(z))
        long = send(x, 4096)
        short = send(x, 2048)
        return _visual_copy(short, long, present, decoded=False).bfloat16().float()


class RankAV(nn.Module):
    def forward(self, slots):
        # Fusion.picture is called only for the visual copy. The normal
        # audio mask identifies AV blocks. Mark the discarded audio slots
        # locally; the last real visual address is always in [-.25, .25].
        return F.pad(slots, (0, 16), value=-1)


class RankWriter(nn.Module):
    def __init__(self, writer):
        super().__init__()
        self.proj = writer.proj

    def forward(self, code, h, w, *, return_cells=False):
        short = code.reshape(len(code), 128, 32)[:, :, :16].flatten(1)
        av = (code[:, -1] == -1)[:, None, None, None]
        cells = torch.where(av, receive(short, h, w), receive(code, h, w))
        projected = self.proj(cells).float()
        if return_cells:
            return projected, cells
        return projected


class CoefficientEvidence(nn.Module):
    """Feed the support and signed values in the writer's coordinate order."""

    def __init__(self):
        super().__init__()
        self.image = nn.Linear(512, 512, bias=False)
        self.video = nn.Linear(512, 512, bias=False)

    def forward(self, cells, frames):
        if frames not in (1, 4):
            raise ValueError("expected an image or four video frames")
        # Explicit nonzero support avoids interpreting every omitted coefficient
        # as observed zero. Compand strong DC components without clipping.
        features = torch.cat(
            (torch.asinh(cells.float() / 0.02), (cells != 0).float()), -1
        )
        return (self.image if frames == 1 else self.video)(features).float()


def install_rank(net):
    net.reader = RankReader(net.reader)
    net.fusion.expand = RankAV()
    head = net.visual.head
    head.writer = RankWriter(head.writer)
    head.rank_image = True
