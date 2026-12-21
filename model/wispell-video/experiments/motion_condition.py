"""Adaptive reference coding inside the visual share of the 4096-D condition."""

import torch
from torch.nn import functional as F

from sparse_heads import PairAV


def warp(ref, shift):
    """Integer shifts per output tile, with a replicated image border."""
    n, _, channels, h, w = ref.shape
    dy, dx = shift.long().repeat_interleave(16, -2).repeat_interleave(16, -1).unbind(-3)
    y = (torch.arange(h, device=ref.device)[:, None] + dy).clamp(0, h - 1)
    x = (torch.arange(w, device=ref.device) + dx).clamp(0, w - 1)
    v = ref.expand(n, dy.size(1), channels, h, w).flatten(-2)
    ix = (y * w + x).flatten(-2).unsqueeze(-2).expand_as(v)
    return v.gather(-1, ix).view(n, dy.size(1), channels, h, w)


def search(ref, gt):
    n, f, _, h, w = gt.shape
    # First candidate holds the current optimum, also for flat regions.
    d = gt.new_tensor(
        [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]]
    )
    shift = gt.new_zeros(n, f, 2, h // 16, w // 16)
    rgb = gt.mean(2, keepdim=True)
    anchor = ref.mean(2, keepdim=True)
    for step in (8, 4, 2, 1):
        proposals = shift[:, :, None] + step * d[:, :, None, None]
        y = warp(anchor, proposals.flatten(1, 2)).unflatten(1, (f, 9))
        loss = F.avg_pool2d((rgb[:, :, None] - y).square().flatten(0, 2), 16)
        ix = loss.view(n, f, 9, 1, h // 16, w // 16).argmin(2, keepdim=True)
        shift = proposals.gather(2, ix.expand(-1, -1, -1, 2, -1, -1)).squeeze(2)
    return shift


def ordered(code):
    return code.view(-1, 128, 2, 16).transpose(1, 2).reshape(-1, 4096)


def interleave(code):
    return code.view(-1, 2, 128, 16).transpose(1, 2).reshape(-1, 4096)


def transmit(code, shifts=None):
    """Reserve one pair for the mode. Shift metadata precedes all pairs.

    Keep the first 2048 scalars self-contained even when the other half of
    the token is used by the audio codec. Zero header means no displacements.
    """
    n = len(code)
    header = code.new_zeros(n, 2)
    if shifts is not None:
        charge = shifts[0].numel()
        if shifts.shape[:3] != (n, 4, 2) or charge + 2 >= 2048:
            raise ValueError("displacements exceed AV visual budget")
        header[:, 1] = charge / 8192
        header = torch.cat((header, shifts.flatten(1).float() / 128), 1)
    return interleave(torch.cat((header, ordered(code)[:, : 4096 - header.size(1)]), 1))


def receive(code, h, w):
    charge = 8 * h * w
    data = ordered(code.float())
    motion = data[:, 1:2] > 0
    shift = torch.where(motion, data[:, 2 : charge + 2], 0.0)
    shift = (128 * shift).round().clamp(-15, 15).reshape(-1, 4, 2, h, w)
    plain = F.pad(data[:, 2:], (0, 2))
    compensated = F.pad(data[:, charge + 2 :], (0, charge + 2))
    return interleave(torch.where(motion, compensated, plain)), shift


class MotionAV(PairAV):
    def forward(self, x):
        # Never apply the learned amplitude gain to metadata.
        count = (x[:, 0, 1].float() * 8192).round().clamp(0, 2046) + 2
        mask = torch.arange(2048, device=x.device)[None, :] < count[:, None]
        scaled = super().forward(x)[:, :, :16]
        return F.pad(torch.where(mask.view_as(x), x, scaled), (0, 16))


def frame_grid(z):
    return z.unflatten(-1, (-1, 256)).permute(0, 3, 4, 1, 2)


def pixels(z, basis):
    z = frame_grid(z)
    return F.conv_transpose2d(z.flatten(0, 1), basis * 64, stride=16).unflatten(
        0, z.shape[:2]
    )


def predictor(prev, shift, basis):
    # Translate only the previously encoded reference. Zero displacement
    # gives the previous grid exactly, even at reduced precision.
    ref = pixels(prev, basis)
    delta = warp(ref, shift) - ref
    change = F.conv2d(delta.flatten(0, 1), basis, stride=16)
    return prev.float().repeat(1, 1, 1, 4) + change.float().unflatten(
        0, shift.shape[:2]
    ).permute(0, 3, 4, 1, 2).flatten(-2)


def layout(head, code, prev, *, return_cells=False):
    h, w = prev.shape[1:3]
    if getattr(head, "rank_image", False):
        from rank_condition import unpack_shift

        pairs, shift = unpack_shift(
            code, h, w, allow_trajectory=getattr(head, "trajectory", False)
        )
    else:
        pairs, shift = receive(code, h, w)
    prior = predictor(prev, shift, head.shift_basis)
    if return_cells:
        reduced, cells = head.writer(pairs, h, w, return_cells=True)
        return prior + head.expand(reduced).float(), cells
    return prior + head.expand(head.writer(pairs, h, w)).float()


def encode_motion(net, z, prev, present):
    head = net.visual.head
    with torch.no_grad():
        shift = search(pixels(prev, head.shift_basis), pixels(z, head.shift_basis))
    # Apply the same trainable encoder to each residual, select using only
    # encoder-side distortion. The decoder receives a single coded candidate.
    reference = predictor(prev, shift, head.shift_basis)
    deltas = [z - prev.repeat(1, 1, 1, 4), z - reference]
    trajectory = getattr(head, "trajectory", False)
    if trajectory:
        if not getattr(head, "rank_image", False):
            raise ValueError("trajectory requires rank motion")
        from rank_condition import fit_trajectory, trajectory_shifts

        endpoint = fit_trajectory(shift)
        linear = predictor(prev, trajectory_shifts(endpoint), head.shift_basis)
        deltas.append(z - linear)
    count = len(deltas)
    compact = net.compress(torch.cat(deltas, 0)).float()
    if getattr(head, "rank_image", False):
        from rank_condition import pack_shift

        plain, b, *extra = net.reader(compact, present.repeat(count)).chunk(count)
        moved = pack_shift(b, shift, present)
        if trajectory:
            linear_code = pack_shift(extra[0], endpoint, present, trajectory=True)
    else:
        a, b = net.reader(compact).chunk(2)
        plain, moved = transmit(a), transmit(b, shift)
    with (
        torch.no_grad(),
        torch.autocast(
            z.device.type,
            enabled=torch.is_autocast_enabled(z.device.type),
            cache_enabled=False,
        ),
    ):
        codes = torch.cat((plain, moved, linear_code) if trajectory else (plain, moved))
        visual = torch.where(present.repeat(count)[:, None], net.fusion.picture(codes), codes)
        trial = layout(head, visual, prev.repeat(count, 1, 1, 1))
        sse = (trial - z.repeat(count, 1, 1, 1)).square().flatten(1).sum(1)
        baseline, aligned, *other = sse.chunk(count)
        use = aligned < baseline
        if trajectory:
            use_linear = other[0] < torch.minimum(baseline, aligned)
    best = torch.where(use[:, None], moved, plain)
    return torch.where(use_linear[:, None], linear_code, best) if trajectory else best


def install_motion(net):
    net.fusion.expand = MotionAV()
    # Fixed change of basis for displacements, separate from the live codec.
    net.visual.head.register_buffer("shift_basis", net.visual.analysis.detach().clone())
