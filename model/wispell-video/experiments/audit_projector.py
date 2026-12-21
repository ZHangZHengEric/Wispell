"""Reset only spatial projections, preserving the trained codecs and visual head."""

import argparse
import json
from pathlib import Path
from collections import Counter

import torch

from audit_all_sources import sources, visual_metrics
from audit_dit_body import load_checkpoint, tr
from summarize_native_grid import paired


def save_projection(net):
    return {
        path: {
            name: t.detach().clone()
            for name, t in net.get_submodule(path).state_dict().items()
        }
        for path in (
            "compress",
            "reader",
            "visual.head.writer",
            "visual.head.expand",
            "visual.head.image_out",
            "fusion.expand",
        )
    }


def restore(net, state):
    for name, module in state.items():
        net.get_submodule(name).load_state_dict(module)


@torch.inference_mode()
def main(path, limit):
    net, args, meta = load_checkpoint([str(path), "--packs", str(limit)])
    assert net.trunk.bypass
    trained = save_projection(net)
    init, _, _ = load_checkpoint([str(path), "--initial-arm", meta["arm"]])
    initial = save_projection(init)
    del init
    torch.hub.set_dir(args[1])
    metric = tr.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    net.visual.head.steps = 1
    rows = []
    for i, spans in enumerate(sources(args)):
        if i >= limit:
            break
        items, _ = tr.prepare(spans)
        xs = [tr.load_span(item, 192, "cuda") for item in items]
        stats = {}
        for mode, weights in (("initial", initial), ("trained", trained)):
            restore(net, weights)
            offset = 0
            # Use a new autocast scope to avoid retaining a stale cast across swaps.
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                for item, (x, refs, w, m) in zip(items, xs, strict=True):
                    kind, _, start, n, *_ = item
                    seed = 42345 + 128 * i + offset
                    offset += n
                    if kind == "music":
                        continue
                    v = kind == "video"
                    label = ("av" if m.any() else "silent") if v else "image"
                    h = net.observed(kind, x, w, m)[0].float()
                    if v:
                        _, pred, _ = net(x, w, m, seed, block_condition=h, sample=True)
                        gt = tr.rgb(x[1:])
                    else:
                        _, pred = net.reconstruct_image(
                            x,
                            references=refs,
                            block_condition=h,
                            sample=True,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                        gt = tr.rgb(x[:, None])
                    row = stats.setdefault(
                        seed, dict(label=label, seed=seed, start=start)
                    )
                    with torch.autocast("cuda", enabled=False):
                        row[mode] = visual_metrics(
                            pred.float().clamp(0, 1), gt, metric, v, True
                        )
        rows.extend(stats.values())
        print("pack", i + 1, flush=True)
    output = {}
    for k in Counter(r["label"] for r in rows):
        group = [r for r in rows if r["label"] == k]
        output[k] = paired(
            [r["trained"] for r in group], [r["initial"] for r in group], k
        )
    filename = f"projection-{meta['arm']}-{meta['step']}-{limit}.jsonl"
    with Path(filename).open("w") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=15)
    a = p.parse_args()
    main(a.checkpoint, a.packs)
