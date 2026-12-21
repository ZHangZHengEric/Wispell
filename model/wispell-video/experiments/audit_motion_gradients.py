"""Measure the temporal STTD gradient within the actual visual loss on held-out packs."""

from collections import defaultdict
import json
from statistics import median
import torch
from audit_dit_body import load_checkpoint, validation_packs, tr
from wispell_video.picture_loss import MS_STTD_SCALES, contrast_view, frame_tail_square


def temporal_sttd(residual):
    return (
        torch.stack(
            [
                frame_tail_square(contrast_view(residual, scale).diff(dim=0) * 0.5)
                for scale in MS_STTD_SCALES
            ]
        ).mean()
        * 0.25
    )


def grad_stats(total, term):
    a, b = total.flatten().float(), term.flatten().float()
    return dict(
        norm_ratio=float(b.norm() / a.norm().clamp_min(1e-20)),
        cosine=float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-20)),
    )


def measure(net, args, count):
    torch.hub.set_dir(args[1])
    lp = tr.LPIPS(net="squeeze", verbose=False).to("cuda").eval().requires_grad_(False)
    head = net.visual.head
    weights = {
        "compress": net.compress.weight,
        "expand": head.expand.weight,
        "space": head.core.blocks[7].space.out.weight,
        "time": head.core.blocks[7].time.out.weight,
    }
    for p in weights.values():
        p.requires_grad_(True)
    logs = defaultdict(list)
    for i, spans in enumerate(validation_packs(args, count)):
        items, _ = tr.prepare(spans)
        xs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            tokens, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, xs)
                )
            )
            hidden = net.trunk(torch.cat(tokens), torch.cat(tags))
        # Keep joint causal context. Differentiate each selected span's visual
        # objective separately at this same packed state. No optimizer steps.
        off = 0
        selected = {"av": 6, "silent": 3}
        for item, (x, _, w, m) in zip(items, xs):
            n = item[3]
            h = hidden[off : off + n]
            seed = 42345 + 128 * i + off
            off += n
            if item[0] != "video":
                continue
            key = "av" if m.any() else "silent"
            if not selected[key]:
                continue
            selected[key] -= 1
            with torch.autocast("cuda", torch.bfloat16):
                flow, pred, _ = net(x, w, m, seed, block_condition=h)
            gt = tr.rgb(x[1:])
            temporal = temporal_sttd(pred.float() - gt)
            picture = tr.video_picture(pred.float(), gt, lp)
            total = flow + picture
            logs[key + "/time_fraction"].append(float((temporal / total).detach()))
            ws = dict(weights, hidden=h, rgb=pred)

            # The grid loss does not transit RGB. The other gradients include it.
            def grads(loss):
                return torch.autograd.grad(loss, tuple(ws.values()), retain_graph=True)

            temporal_grad = grads(temporal)
            full_grad = grads(total)
            for name, a, b in zip(ws, full_grad, temporal_grad):
                for stat, value in grad_stats(a, b).items():
                    logs[f"{key}/{name}/{stat}"].append(value)
        print("pack", i + 1, flush=True)
    return {k: median(v) for k, v in logs.items()}


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    print(
        json.dumps(
            dict(**meta, scores=measure(net, args, meta["packs"])), allow_nan=False
        )
    )
