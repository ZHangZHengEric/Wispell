"""Which parts of the training objective move a shared DiT projection?"""

from collections import defaultdict
import json
from statistics import median
import torch
from torch.nn import functional as F
from audit_dit_body import load_checkpoint, validation_packs, tr
from wispell_video.picture_loss import ms_sttd_image, ms_sttd_chunk, LPIPS_WEIGHT


def geometry(grid, sttd, perc, rgb):
    total = grid + sttd + perc

    def cos(a, b):
        return float((a @ b) / (a.norm() * b.norm()).clamp_min(1.0e-20))

    def ratio(a):
        return float(a.norm() / total.norm().clamp_min(1.0e-20))

    return dict(
        grid_ratio=ratio(grid),
        sttd_ratio=ratio(sttd),
        lpips_ratio=ratio(perc),
        rgb_ratio=ratio(rgb),
        rgb_grid=cos(rgb, grid),
        rgb_sttd=cos(rgb, sttd),
        rgb_lpips=cos(rgb, perc),
        rgb_all=cos(rgb, total),
        rgb_plus_mse=cos(rgb, total + rgb),
        all_plus_mse=cos(total, total + rgb),
    )


def audit(net, args, count):
    torch.hub.set_dir(args[1])
    lp = tr.LPIPS(net="squeeze", verbose=False).to("cuda").eval().requires_grad_(False)
    weight = net.visual.head.core.blocks[7].space.out.weight.requires_grad_(True)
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
        selected = {"av": 6, "silent": 3, "image": 8}
        off = 0
        for item, (x, refs, w, m) in zip(items, xs):
            n = item[3]
            h = hidden[off : off + n]
            seed = 42345 + 128 * i + off
            off += n
            if item[0] == "music":
                continue
            video = item[0] == "video"
            key = ("av" if m.any() else "silent") if video else "image"
            if not selected[key]:
                continue
            selected[key] -= 1
            with torch.autocast("cuda", torch.bfloat16):
                if video:
                    grid, pred, _ = net(x, w, m, seed, block_condition=h)
                else:
                    grid, pred = net.reconstruct_image(
                        x,
                        block_condition=h,
                        references=refs,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                    )[:2]
            gt = tr.rgb(x[1:] if video else x[:, None])
            pad = (0, max(0, 64 - gt.shape[-1]), 0, max(0, 64 - gt.shape[-2]))
            err = pred.float() - gt
            sttd = (
                ms_sttd_chunk(err, len(err), len(err) - 1)
                if video
                else ms_sttd_image(err)
            )
            perc = (
                LPIPS_WEIGHT
                * lp(
                    F.pad(pred.float().clamp(0, 1), pad, mode="replicate"),
                    F.pad(gt, pad, mode="replicate"),
                    normalize=True,
                ).mean()
            )
            grads = [
                torch.autograd.grad(loss, weight, retain_graph=True)[0].flatten()
                for loss in [grid, sttd, perc, err.square().mean()]
            ]
            for k, v in geometry(*grads).items():
                logs[key + "/" + k].append(v)
        print("pack", i + 1, flush=True)
    return {k: median(vals) for k, vals in logs.items()}


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    print(
        json.dumps(
            dict(**meta, scores=audit(net, args, meta["packs"])), allow_nan=False
        )
    )
