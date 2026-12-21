"""Spatial/temporal rate diagnostics. No model scores or training updates.

Test fixed and content-dependent allocation on the same 16x16 cosine basis.
The free-index curve is an optimistic diagnostic, never a valid 4096-D model.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_reconstruction_target import prefetch, schedule, tr
from structured_media import spatial_basis


def transform(x):
    if x.shape[1] == 1:
        return x
    a, b, c, d = x.unbind(1)
    # Anchor scaling accounts for the reuse of b in all four frames.
    return torch.stack((2 * b, d - b, a - b, c - b), 1)


def inverse(x):
    if x.shape[1] == 1:
        return x
    root, d, a, c = x.unbind(1)
    b = root / 2
    return torch.stack((b + a, b, b + c, b + d), 1)


def fixed(x, budget, order):
    n, streams, channels, h, w = x.shape
    counts = [0] * streams
    out = torch.zeros_like(x)
    for j in range(math.ceil(budget / (h * w))):
        s = order[j % len(order)]
        k = counts[s]
        length = min(h * w, budget - j * h * w)
        if k < channels:
            out[:, s, k].flatten(1)[:, :length] = x[:, s, k].flatten(1)[:, :length]
        counts[s] += 1
    return out


def sparse(x, count):
    flat = x.flatten(1)
    index = flat.abs().topk(min(count, flat.shape[1]), sorted=False).indices
    return torch.zeros_like(flat).scatter_(1, index, flat.gather(1, index)).view_as(x)


def candidates(delta, budget):
    video = delta.shape[1] > 1
    x = transform(delta)
    yield "basis", delta
    yield "separate", fixed(delta, budget, range(delta.shape[1]))
    if video:
        yield "anchor_only", inverse(fixed(x, budget, [0]))
        yield "anchor_motion", inverse(fixed(x, budget, [0, 0, 1, 0, 2, 0, 3, 0]))
    yield "sparse_pairs", inverse(sparse(x, budget // 2))
    yield "free_index", inverse(sparse(x, budget))
    yield "free_index_2x", inverse(sparse(x, 2 * budget))


def analyse(gt, prev, basis, budget):
    n, frames, _, h, w = gt.shape
    z = (gt - prev).flatten(0, 1)
    z = F.pad(z, (0, -w % 16, 0, -h % 16), mode="replicate")
    delta = F.conv2d(z, basis, stride=16).unflatten(0, (n, frames))
    for mode, code in candidates(delta, budget):
        rec = F.conv_transpose2d(code.flatten(0, 1), basis, stride=16)
        y = rec[..., :h, :w].unflatten(0, (n, frames)) + prev
        yield mode, (gt - y.clamp(0, 1)).square().flatten(1).sum(1)


@torch.inference_mode()
def measure(args):
    totals = defaultdict(Counter)
    basis = spatial_basis().cuda()
    draw = (item for item in schedule(args, False) if item[0][0] != "music")
    with (
        ThreadPoolExecutor(max_workers=3) as pool,
        Path("coefficient-budget.jsonl").open("w") as out,
    ):
        for i, (item, seed, loaded) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, _, valid = item
            x = loaded[0].cuda()
            if kind == "image":
                gt = tr.rgb(x[:, None])[:, None]
                prev = gt.new_full((1, 1, 3, 1, 1), 0.5)
                label = kind
            else:
                gt = tr.rgb(x[1:]).unflatten(0, (n, 4))
                prev = tr.rgb(x[:-1, -1:])[:, None]
                label = "av" if valid.any() else "silent"
            budget = 2048 if label == "av" else 4096
            scores = {k: v.tolist() for k, v in analyse(gt, prev, basis, budget)}
            scores["pixels"] = [gt[0].numel()] * n
            print(
                json.dumps(
                    dict(
                        label=label,
                        source=info["id"],
                        start=start,
                        seed=seed,
                        scores=scores,
                    )
                ),
                file=out,
            )
            for name, values in scores.items():
                totals[label][name] += sum(values)
                if kind == "video":
                    totals[label + "_first"][name] += values[0]
                    totals[label + "_later"][name] += sum(values[1:])
            if i % 128 == 127:
                print(i + 1, flush=True)
    return {
        k: {m: 10 * math.log10(v["pixels"] / e) for m, e in v.items() if m != "pixels"}
        for k, v in totals.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            measure(json.loads(Path("train_args.json").read_text())), allow_nan=False
        )
    )
