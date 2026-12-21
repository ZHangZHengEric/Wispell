"""Separate errors due to late evaluation time and recursive state updates.

All paths share the exact first prediction and initial noise. The target is
visible to the scorer only. The restart paths are diagnostics, not Euler solves.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr


def paths(endpoint, noise, steps=16):
    """Replay at equal t on the training self-interpolant and the ODE path."""
    state = noise.float()
    first = endpoint(state, state.new_zeros(len(state)))
    yield 0, dict(first=first)
    estimate = restart = first
    for i in range(1, steps):
        u = i / steps
        t = state.new_full((len(state),), u)
        state = state + (estimate - state) / (steps - i + 1)
        estimate = endpoint(state, t)
        restart = endpoint(torch.lerp(noise.float(), restart.float(), u), t)
        if i in (1, steps // 4, steps // 2, 3 * steps // 4, steps - 2, steps - 1):
            direct = endpoint(torch.lerp(noise.float(), first.float(), u), t)
            yield i, dict(euler=estimate, restart=restart, first_replay=direct)


def score(y, first, gt):
    err = gt - first
    shift = y - first
    return dict(
        pixels=gt.numel(),
        sse=float((gt - y).square().sum()),
        correction=float(shift.square().sum()),
        dot=float((shift * err).sum()),
    )


def summarize(rows):
    totals = defaultdict(Counter)
    for r in rows:
        for k, v in r["values"].items():
            totals[r["label"] + "/" + k].update(v)
    result = {}
    for k, v in totals.items():
        result[k] = dict(
            psnr=10 * math.log10(v["pixels"] / v["sse"]),
            rms=255 * math.sqrt(v["correction"] / v["pixels"]),
            align=v["dot"] / max(v["correction"], 1e-24),
        )
    return result


@torch.inference_mode()
def measure(net, args, meta):
    head = net.visual.head
    assert net.trunk.bypass
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    path = Path(f"flow-paths-{meta['arm']}-{meta['step']}.jsonl")
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, *_ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            gt = tr.rgb(x[1:] if video else x[:, None])
            values = {}
            with torch.autocast("cuda", torch.bfloat16):
                h = net.observed(kind, x, w, m)[0]
                head.ablation, head.steps, head.calls = "two", 2, 0
                if video:
                    net(x, w, m, seed, sample=True, block_condition=h)
                else:
                    net.reconstruct_image(
                        x,
                        references=refs,
                        block_condition=h,
                        sample=True,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                    )
                assert head.calls == 2
                ctx, noise = head.condition, head.start
                del head.condition, head.start, head.final_grid
                head.ablation = None
                for j, grids in paths(
                    lambda state, t: head.endpoint(ctx, state, t), noise
                ):
                    for name, z in grids.items():
                        y = net.visual.decode(z, *gt.shape[-2:]).float().clamp(0, 1)
                        if j == 0:
                            first = y
                        values[f"{j}/{name}"] = score(y, first, gt)
            row = dict(
                label=label, source=info["id"], seed=seed, start=start, values=values
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out)
            if i % 96 == 95:
                print("sources", i + 1, flush=True)
                out.flush()
    return summarize(rows)


if __name__ == "__main__":
    model, argv, metadata = load_checkpoint()
    print(json.dumps(measure(model, argv, metadata), allow_nan=False))
