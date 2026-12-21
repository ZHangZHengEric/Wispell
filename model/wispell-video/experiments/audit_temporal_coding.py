"""Measure temporal bottlenecks at initialization on fixed held-out windows.

No learned model scores. All coded modes use a decoded previous frame. The
unlimited and global-support controls are diagnostics without an on-wire format.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_coefficient_budget import transform, inverse, sparse
from audit_reconstruction_target import prefetch, schedule, tr
from sparse_heads import addresses, group_count
from motion_condition import search, warp
from structured_media import spatial_basis


def analyse(x, basis):
    return F.conv2d(x.flatten(0, 1), basis, stride=16).unflatten(0, x.shape[:2])


def render(z, basis):
    return F.conv_transpose2d(z.flatten(0, 1), basis, stride=16).unflatten(
        0, z.shape[:2]
    )


def truncate(z):
    return torch.cat((z[:, 0, :160], *[frame[:, :32] for frame in z.unbind(1)[1:]]), 1)


def restore(c):
    root, *rest = c.split((160, 32, 32, 32), dim=1)
    return torch.stack(
        [F.pad(frame, (0, 0, 0, 0, 0, 256 - frame.size(1))) for frame in (root, *rest)],
        1,
    )


def indices(device):
    # Match the exact interleaving of lift_pair() in the trained model.
    return (
        torch.arange(32, device=device)[:, None]
        * torch.tensor([5, 5, 1, 5, 1, 5, 1, 5], device=device)
        + torch.tensor([0, 1, 160, 2, 192, 3, 224, 4], device=device)
    ).flatten()


def pack(c, size):
    n, _, h, w = c.shape
    groups = group_count(h * w)
    if size <= 0 or size % 2 or size > groups * 512:
        raise ValueError("invalid pair budget")
    x = c.index_select(1, indices(c.device)).flatten(2).transpose(1, 2)
    x = F.pad(x, (0, 0, 0, groups - h * w))
    cell = addresses(groups, torch.arange(256, device=c.device))
    x = x.gather(1, cell.expand(n, -1, -1))
    k = math.ceil(size / (2 * groups))
    ch = x.abs().topk(k, sorted=True).indices
    pairs = torch.stack((x.gather(2, ch), ch.float()), -1)
    return pairs.transpose(1, 2).reshape(n, -1)[:, :size].bfloat16()


def unpack(code, h, w):
    n, size = code.shape
    groups = group_count(h * w)
    group = torch.arange(size // 2, device=code.device) % groups
    values, ch = code.float().reshape(n, -1, 2).unbind(-1)
    ch = ch.long()
    cell = (group + 37 * ch) % groups
    ix = cell * 256 + indices(code.device)[ch]
    x = values.new_zeros(n, groups * 256).scatter_add_(1, ix, values)
    return (
        x[:, : h * w * 256].reshape(n, h * w, 256).transpose(1, 2).reshape(n, 256, h, w)
    )


def chain(z):
    a, b, c, d = z.unbind(1)
    return torch.stack((2 * b, d - c, a - b, math.sqrt(2) * (c - b)), 1)


def unchain(z):
    root, d, a, c = z.unbind(1)
    b = root / 2
    return torch.stack((b + a, b, b + c / math.sqrt(2), b + c / math.sqrt(2) + d), 1)


def predict(gt, prev, basis, size):
    target = analyse(gt, basis)
    reference = analyse(prev, basis)
    z = target - reference
    h, w = z.shape[-2:]
    x = transform(z)
    c = truncate(x)
    yield "codec", render(target, basis)
    yield "lift_unlimited", render(reference + inverse(restore(c)), basis)
    yield "full_global", render(reference + inverse(sparse(x, size // 2)), basis)
    yield (
        "lift_global",
        render(reference + inverse(restore(sparse(c, size // 2))), basis),
    )

    def send(coeff, budget):
        return restore(unpack(pack(truncate(coeff), budget), h, w))

    yield "grouped", render(reference + inverse(send(x, size)), basis)
    yield "chain", render(reference + unchain(send(chain(z), size)), basis)
    # Charge two BF16 coordinates per tile for each displaced frame. The
    # decoder reconstitutes the predictor from the reference and token alone.
    past = render(reference, basis)
    shift = search(past, gt)
    charge = shift[0].numel()
    prediction = analyse(warp(past, shift.bfloat16()), basis)
    diff = target - prediction
    yield (
        "warp_past",
        render(prediction + inverse(send(transform(diff), size - charge)), basis),
    )
    # Separate three displacements from frame 1 to frames 3,0,2.
    anchor = render(target[:, 1:2], basis)
    shift = search(anchor, gt[:, [3, 0, 2]])
    charge = shift[0].numel()
    pred = analyse(warp(anchor, shift.bfloat16()), basis)
    coeff = torch.cat((2 * z[:, 1:2], target[:, [3, 0, 2]] - pred), 1)
    decoded = send(coeff, size - charge)
    root = decoded[:, :1] / 2 + reference
    rec = analyse(warp(render(root, basis), shift.bfloat16()), basis) + decoded[:, 1:]
    yield "warp_anchor", render(torch.cat((root, rec), 1)[:, [2, 0, 3, 1]], basis)


@torch.inference_mode()
def measure(args):
    totals = defaultdict(Counter)
    basis = spatial_basis().cuda()
    draw = (item for item in schedule(args, False) if item[0][0] == "video")
    with (
        ThreadPoolExecutor(max_workers=3) as pool,
        Path("temporal-budget.jsonl").open("x") as out,
    ):
        for i, (item, seed, loaded) in enumerate(prefetch(pool, draw)):
            _, info, start, n, _, valid = item
            x = loaded[0].cuda()
            gt = tr.rgb(x[1:]).unflatten(0, (n, 4))
            prev = tr.rgb(x[:-1, -1:])[:, None]
            label = "av" if valid.any() else "silent"
            h, w = gt.shape[-2:]

            def pad(v):
                return F.pad(
                    v.flatten(0, 1), (0, -w % 16, 0, -h % 16), mode="replicate"
                ).unflatten(0, v.shape[:2])

            scores = {"pixels": [gt[0].numel()] * n}
            for mode, y in predict(
                pad(gt), pad(prev), basis, 2048 if label == "av" else 4096
            ):
                scores[mode] = (
                    (gt - y[..., :h, :w].clamp(0, 1))
                    .square()
                    .flatten(1)
                    .sum(1)
                    .tolist()
                )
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
            for name, v in scores.items():
                totals[label][name] += sum(v)
                totals[label + "_first"][name] += v[0]
                totals[label + "_later"][name] += sum(v[1:])
            if i % 64 == 63:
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
