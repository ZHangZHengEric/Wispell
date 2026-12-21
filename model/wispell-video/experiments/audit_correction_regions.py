"""Where does the inferred endpoint improve the received spatial estimate?"""

import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr


def regions(layout, gt, previous=None):
    if previous is None:
        # Local contrast is observable from the token alone.
        x = F.pad(layout, (1, 1, 1, 1), mode="replicate")
        smooth = F.avg_pool2d(x, 3, 1)
        edge = (layout - smooth).abs().mean(1) > 5 / 255
        yield "low_contrast", ~edge
        yield "edge", edge
        return
    first = torch.arange(len(layout), device=layout.device)[:, None, None] < 4
    yield "first", first.expand(-1, *layout.shape[-2:])
    for signal, name in ((layout, "observed"), (gt, "true")):
        change = (signal - previous).abs().mean(1) > 10 / 255
        yield name + "_static", ~first & ~change
        yield name + "_moving", ~first & change


def terms(start, final, gt, previous=None):
    wanted = gt - start
    move = final - start
    stats = torch.stack(
        [
            wanted.square().mean(1),
            (gt - final).square().mean(1),
            move.square().mean(1),
            (wanted * move).mean(1),
        ],
        dim=0,
    )
    groups = dict(regions(start, gt, previous))
    masks = torch.stack(list(groups.values())).float().flatten(1)
    totals = torch.cat([masks.sum(1, keepdim=True), masks @ stats.flatten(1).T], dim=1)
    return {
        id: dict(zip(("pixels", "initial", "final", "move", "dot"), v, strict=True))
        for id, v in zip(groups, totals.tolist(), strict=True)
        if v[0] > 0
    }


def describe(v):
    pixels, base, end = v["pixels"], v["initial"], v["final"]
    power = v["move"]
    return dict(
        pixels=int(pixels),
        projector=10 * math.log10(pixels / max(base, 1e-20)),
        full=10 * math.log10(pixels / max(end, 1e-20)),
        delta_db=10 * math.log10(max(base, 1e-20) / max(end, 1e-20)),
        sse_change=end - base,
        cosine=v["dot"] / math.sqrt(max(base * power, 1e-20)),
        movement_rms=255 * math.sqrt(power / pixels),
        target_rms=255 * math.sqrt(base / pixels),
    )


@torch.inference_mode()
def run(net, args, meta):
    assert net.trunk.bypass
    head = net.visual.head
    head.steps = 2
    totals = defaultdict(Counter)
    draw = (it for it in schedule(args, False) if it[0][0] != "music")
    path = Path(f"regions-{meta['arm']}-{meta['step']}.jsonl")
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("w") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, *_ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            gt = tr.rgb(x[1:] if video else x[:, None])
            prev = tr.rgb(x[:-1, -1:].expand(-1, 4, -1, -1, -1)) if video else None
            with torch.autocast("cuda", torch.bfloat16):
                h = net.observed(kind, x, w, m)[0]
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
                spatial = net.visual.decode(head.condition[1], *gt.shape[-2:])
                del head.condition, head.start, head.final_grid
                head.ablation = None
            row = terms(spatial.float().clamp(0, 1), y.float().clamp(0, 1), gt, prev)
            for key, v in row.items():
                totals[label + "/" + key].update(v)
            print(
                json.dumps(
                    dict(
                        kind=label,
                        source=info["id"],
                        seed=seed,
                        start=start,
                        regions=row,
                    ),
                    allow_nan=False,
                ),
                file=out,
            )
            if i % 128 == 127:
                out.flush()
                print("sources", i + 1, flush=True)
    return {k: describe(v) for k, v in totals.items()}


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    stats = run(net, args, meta)
    print(json.dumps(dict(**meta, stats=stats), allow_nan=False))
