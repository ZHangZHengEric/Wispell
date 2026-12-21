"""Auxiliary two-draw energy score for partially observed visual conditions."""

import random

import torch
from torch.nn import functional as F


def reduce_visual_pairs(code, present, factor):
    """Keep a ranked prefix of value/address pairs. Never perturb sound slots."""
    if factor not in (2, 4, 8) or code.shape != (len(present), 4096):
        raise ValueError("expected a supported sparse budget")
    parts = code.unflatten(-1, (128, 32))
    first, second = parts.split(16, -1)
    # The second half is either the audio packet or the weaker visual pairs.
    # All retained pairs fit in the first half, including on silent sources.
    limit = torch.where(present, 2048 // factor, 4096 // factor)
    keep = torch.arange(2048, device=code.device)[None, :] < limit[:, None]
    visual = torch.where(keep.view_as(first), first, 0.0)
    rest = torch.where(present[:, None, None], second, 0.0)
    return torch.cat((visual, rest), -1).flatten(1)


def energy(first, second, target):
    """Unbiased two-sample energy score in each 256-D codec cell."""

    def dist(x, y):
        d = (x.float() - y.float()).unflatten(-1, (-1, 256))
        return torch.linalg.vector_norm(d, dim=-1) / 16

    truth = target.detach()
    return 0.5 * (dist(first, truth) + dist(second, truth) - dist(first, second)).mean()


def budget(seed):
    # Deterministic on resume, without altering the data or main noise stream.
    rng = random.Random(seed ^ 0x5ACE81)
    return rng.choice((2, 4, 8)) if rng.randrange(4) == 0 else None


def auxiliary_score(net, kind, condition, x, refs, valid, seed):
    factor = budget(seed)
    if factor is None:
        return None
    if not net.trunk.bypass or condition is None or kind not in ("image", "video"):
        raise ValueError("requires an observed visual condition")
    visual = net.visual
    head = visual.head
    n = len(condition)
    if kind == "image":
        present = torch.zeros(n, device=x.device, dtype=torch.bool)
        h = reduce_visual_pairs(condition, present, factor)
        with (
            torch.no_grad(),
            torch.autocast(
                x.device.type,
                enabled=torch.is_autocast_enabled(x.device.type),
                cache_enabled=False,
            ),
        ):
            target = visual.encode_target_grid(x)
        prepared = visual.image_conditions(h, *target.shape[1:3], refs)
    else:
        from train_full_picture import history_memories

        present = valid.view(n, -1).any(-1)
        raw = reduce_visual_pairs(condition, present, factor)
        layout = torch.where(present[:, None], net.fusion.picture(raw), raw)
        previous = x[:-1]
        prefix, start = net.visual_history(previous, None)
        coarse = F.linear(prefix, visual.analysis.flatten(1)).flatten(-2)
        prev = visual.encode(previous)
        memory = history_memories(head.memory, coarse, prev, start)
        prepared = head.prepare((layout, raw), [prev], memory=memory)
        with (
            torch.no_grad(),
            torch.autocast(
                x.device.type,
                enabled=torch.is_autocast_enabled(x.device.type),
                cache_enabled=False,
            ),
        ):
            target = visual.encode(x[1:])
    gen = torch.Generator(device=x.device).manual_seed(seed ^ 0x75E222)
    t = condition.new_zeros(n, dtype=torch.float32)

    def sample():
        noise = torch.randn(target.shape, device=x.device, generator=gen)
        return head.endpoint(prepared, noise * visual.noise_std, t)

    return energy(sample(), sample(), target)
