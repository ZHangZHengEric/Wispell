"""Optional first-epoch cache builder for the causal 24 kHz codec."""
import torch


@torch.no_grad()
def compact_cache(codec, batches, timings=None):
    """Sort only inside one cache chunk. Never join independent audio streams.

    A row retains all samples through its last valid target, including the
    warm-up and any holes. Rebuild order before the causal sequence sampler.
    """
    if not batches:
        return torch.empty(0, 12193, dtype=torch.float16)

    def mark(key):
        if timings is not None:
            evt = torch.cuda.Event(enable_timing=True)
            evt.record()
            timings.append((key, evt))

    mark("start")
    mask = torch.cat([m for _, m in batches])
    rows, span = mask.shape
    assert span == 257
    lengths = (mask * torch.arange(1, span + 1)).amax(1)
    order = lengths.argsort(descending=True, stable=True)
    starts = ~torch.nn.functional.pad(mask[:, :-1], (1, 0), value=False)
    slots = mask.flatten().nonzero().flatten()
    n = len(slots)
    if n == 0:
        return torch.empty(0, 12193, dtype=torch.float16)
    pos = torch.full((rows * span,), -1, dtype=torch.long)
    pos[slots] = torch.arange(n)
    pos = pos.view(rows, span)
    groups = []
    # Preserve the original last minibatch shape for numerical parity.
    if len(batches[-1][0]) != 4:
        tail = len(batches[-1][0])
        groups.append((torch.arange(rows - tail, rows), span))
        order = order[order < rows - tail]
    for indices in order.split(4):
        if not len(indices):
            continue
        size = int(lengths[indices[0]])
        if size:
            groups.append((indices, min(span, ((size + 15) // 16) * 16)))
    x = torch.cat(
        [w.view(len(w), span, 4000).cuda(non_blocking=True) for w, _ in batches]
    )
    out = torch.empty((n, 12193), device=x.device, dtype=torch.float16)
    valid_wave = x.flatten(0, 1).index_select(0, slots.cuda(non_blocking=True))
    out[:, 4096] = starts[mask].cuda(non_blocking=True)
    out[:, 4097:8097] = valid_wave
    mark("input")
    for indices, size in groups:
        dest = pos[indices, :size].flatten()
        src = (dest >= 0).nonzero().flatten()
        if not len(src):
            continue
        wave = x.index_select(0, indices.cuda(non_blocking=True))[:, :size].contiguous()
        z = codec.stats.normalize(codec.encode(wave.flatten(1))[0]).reshape(-1, 4096)
        out[:, :4096].index_copy_(
            0,
            dest[src].cuda(non_blocking=True),
            z.index_select(0, src.cuda(non_blocking=True)).half(),
        )
    mark("continuous")
    # Preserve the original CUDA convolution lane for each valid cold row.
    # With TF32 the same input can round differently after naive compaction.
    lanes = slots.remainder(4 * span).remainder(32)
    buckets = [torch.where(lanes == j)[0] for j in range(32)]
    height = max(map(len, buckets))
    plan = torch.full((height, 32), -1, dtype=torch.long)
    for lane, idx in enumerate(buckets):
        plan[: len(idx), lane] = idx
    for assignment in plan.flatten().split(1024):
        src = (assignment >= 0).nonzero().flatten()
        if not len(src):
            continue
        feed = valid_wave.index_select(
            0, assignment.clamp_min(0).cuda(non_blocking=True)
        )
        if len(feed) < 64:
            feed = torch.nn.functional.pad(feed, (0, 0, 0, 64 - len(feed)))
        cold = codec.stats.normalize(codec.encode(feed)[0]).reshape(-1, 4096)
        out[:, 8097:].index_copy_(
            0,
            assignment[src].cuda(non_blocking=True),
            cold.index_select(0, src.cuda(non_blocking=True)).half(),
        )
    mark("cold")
    finite = torch.isfinite(out).all()
    mark("check")
    cpu = torch.empty_like(out, device="cpu", pin_memory=True)
    cpu.copy_(out, non_blocking=True)
    mark("transfer")
    if not finite.item():
        raise ValueError("nonfinite latent")
    return cpu
