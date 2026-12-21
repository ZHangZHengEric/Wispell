"""Paired block ablation using the training picture objective at actual inference."""

from collections import defaultdict
import json
import math
from statistics import mean
import torch
import torch.nn.functional as F
from audit_dit_body import load_checkpoint, validation_packs, tr
from audit_motion_gradients import temporal_sttd
from wispell_video.picture_loss import ms_sttd_image, ms_sttd_chunk, joint_picture_loss


def score(pred, gt, lp, is_video):
    pad = (0, max(0, 64 - gt.shape[-1]), 0, max(0, 64 - gt.shape[-2]))
    y = pred.float().clamp(0, 1)
    e = y - gt
    dist = ms_sttd_chunk(e, len(e), len(e) - 1) if is_video else ms_sttd_image(e)
    perc = lp(
        F.pad(y, pad, mode="replicate"),
        F.pad(gt, pad, mode="replicate"),
        normalize=True,
    ).mean()
    out = dict(
        ms_sttd=float(dist),
        lpips=float(perc),
        picture=float(joint_picture_loss(dist, perc)),
        mse=float(e.square().mean()),
    )
    if is_video:
        out.update(temporal=float(temporal_sttd(e)))
    return out


def summarize(rows):
    result = {}
    for label, items in rows.items():
        for key in items[0]["full"]:
            x = [r["full"][key] for r in items]
            y = [r["no_blocks"][key] for r in items]
            prefix = f"{label}/{key}/"
            for mode in items[0]:
                result[prefix + mode] = mean(r[mode][key] for r in items)
            result[prefix + "wins"] = sum(a < b for a, b in zip(x, y))
            result[prefix + "reduction"] = 1 - mean(x) / max(mean(y), 1e-20)
            if key == "mse":
                result[prefix + "psnr_gain"] = 10 * math.log10(
                    mean(y) / max(mean(x), 1e-20)
                )
    return result


@torch.inference_mode()
def evaluate(net, args, count):
    torch.hub.set_dir(args[1])
    lp = tr.LPIPS(net="squeeze", verbose=False).to("cuda").eval().requires_grad_(False)
    rows = defaultdict(list)
    head = net.visual.head
    core = head.core
    blocks = core.blocks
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
        off = 0
        for item, (x, refs, w, m) in zip(items, xs):
            n = item[3]
            h = hidden[off : off + n]
            seed = 42345 + 128 * i + off
            off += n
            if item[0] == "music":
                continue
            video = item[0] == "video"
            label = ("av" if m.any() else "silent") if video else "image"
            gt = tr.rgb(x[1:] if video else x[:, None])
            record = {}
            for key in ("full", "no_blocks", "no_state", "one"):
                core.blocks = torch.nn.ModuleList() if key == "no_blocks" else blocks
                head.steps = 1 if key == "one" else 2
                head.ablation = key
                with torch.autocast("cuda", torch.bfloat16):
                    if video:
                        _, pred, _ = net(x, w, m, seed, sample=True, block_condition=h)
                    else:
                        _, pred = net.reconstruct_image(
                            x,
                            block_condition=h,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                record[key] = score(pred, gt, lp, video)
            rows[label].append(record)
        print("pack", i + 1, flush=True)
    return summarize(rows)


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    print(
        json.dumps(
            dict(**meta, scores=evaluate(net, args, meta["packs"])), allow_nan=False
        )
    )
