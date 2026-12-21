"""Paired seed sensitivity at a fixed inference budget, with unchanged history."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from condition_energy import reduce_visual_pairs
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr


def blur(x):
    """Remove spatial detail in the current content only."""
    shape = x.shape
    h, w = shape[-3:-1]
    frames = x.reshape(-1, h, w, 3).permute(0, 3, 1, 2).float()
    small = F.interpolate(frames, (min(8, h), min(8, w)), mode="area")
    y = F.interpolate(small, (h, w), mode="bilinear", align_corners=False)
    return y.permute(0, 2, 3, 1).round().to(x.dtype).reshape(shape)


def conditions(net, kind, x, wave, mask):
    original = net.observed(kind, x, wave, mask)[0]
    if kind == "image":
        return original, net.observed(kind, blur(x), wave, mask)[0]
    weak = []
    blocks = blur(x[1:])
    for i, (w, m) in enumerate(
        zip(wave.split(4000, -1), mask.split(4000, -1), strict=True)
    ):
        pair = torch.cat([x[i : i + 1], blocks[i : i + 1]])
        weak.append(net.observed(kind, pair, w, m)[0])
    return original, torch.cat(weak)


def metrics(images, target):
    y = torch.stack(images).float().clamp(0, 1)
    return dict(
        pixels=target.numel(),
        power=float(y.var(0, unbiased=False).sum()),
        error=float((y - target).square().sum() / len(y)),
        first_error=float((y[0] - target).square().sum()),
    )


def aggregate(rows):
    result = {}
    for kind in ("image", "av", "silent"):
        matched = [r for r in rows if r["kind"] == kind]
        ratios = [
            (r["weak"]["power"] / max(r["clear"]["power"], 1e-20)) ** 0.5
            for r in matched
        ]
        stats = dict(
            sources=len(matched),
            median_ratio=median(ratios),
            higher=sum(x > 1 for x in ratios),
        )
        for level in ("clear", "weak"):

            def total(key):
                return sum(r[level][key] for r in matched)

            pixels = total("pixels")
            stats[level] = dict(
                sd=255 * math.sqrt(total("power") / pixels),
                psnr=10 * math.log10(pixels / max(total("error"), 1e-20)),
                first_psnr=10 * math.log10(pixels / max(total("first_error"), 1e-20)),
            )
        result[kind] = stats
    return result


@torch.inference_mode()
def run(net, args, meta, seeds, factor=None):
    assert net.trunk.bypass and seeds >= 2
    head = net.visual.head
    head.steps = 2
    rows = []
    draw = (it for it in schedule(args, False) if it[0][0] != "music")
    prefix = "spread" if factor is None else f"retain-1of{factor}"
    if factor is not None:
        from sparse_heads import PairReader

        if not isinstance(net.reader, PairReader) or hasattr(head, "shift_basis"):
            raise ValueError("requires ranked sparse pairs without motion headers")
    path = Path(f"{prefix}-{meta['arm']}-{meta['step']}-{seeds}.jsonl")
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("w") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, *_ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            gt = tr.rgb(x[1:] if video else x[:, None])
            row = dict(kind=label, source=info["id"], seed=seed, start=start)
            with torch.autocast("cuda", torch.bfloat16):
                if factor is None:
                    codes = conditions(net, kind, x, w, m)
                else:
                    original = net.observed(kind, x, w, m)[0]
                    present = (
                        m.reshape(n, -1).any(-1)
                        if video
                        else torch.zeros(n, dtype=torch.bool, device=x.device)
                    )
                    codes = original, reduce_visual_pairs(original, present, factor)
                for level, h in zip(("clear", "weak"), codes, strict=True):
                    assert h.shape == (n, 4096)
                    head.ablation, head.calls = "two", 0
                    if video:
                        _, y, _ = net(x, w, m, seed, block_condition=h, sample=True)
                    else:
                        _, y = net.reconstruct_image(
                            x,
                            references=refs,
                            block_condition=h,
                            sample=True,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                    assert head.calls == 2
                    prepared, noise = head.condition, head.start
                    del head.condition, head.start, head.final_grid
                    head.ablation = None
                    images = [y]
                    for j in range(1, seeds):
                        gen = torch.Generator(device="cuda").manual_seed(
                            seed + 1000000 * j
                        )
                        z = (
                            torch.randn(noise.shape, device=noise.device, generator=gen)
                            * net.visual.noise_std
                        )
                        pred = head.sample_endpoint_flow(prepared, z)
                        images.append(net.visual.decode(pred, *gt.shape[-2:]))
                    row[level] = metrics(images, gt)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            rows.append(row)
            if i % 64 == 63:
                print("sources", i + 1, flush=True)
    return aggregate(rows)


if __name__ == "__main__":
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--seeds", type=int, default=4)
    flags.add_argument("--reduce-pairs", type=int, choices=(2, 4, 8))
    a, rest = flags.parse_known_args()
    net, args, meta = load_checkpoint(rest)
    result = run(net, args, meta, a.seeds, a.reduce_pairs)
    if a.reduce_pairs:
        meta["reduction_factor"] = a.reduce_pairs
    print(
        json.dumps(dict(**meta, seeds=a.seeds, steps=2, stats=result), allow_nan=False)
    )
