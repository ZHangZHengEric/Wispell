"""Attribute squared-error tail risk to a fixed true-motion region, including edge endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fit_dit_clip import (
    FrozenTrunk,
    DisplayCodec,
    live_inputs,
    one_trunk,
    amp,
    draw,
    advance,
    hand_region,
)
from audit_hard_pixels import load_head


def pixels(r, mask):
    q = r.square().mean(1).flatten(1)
    m = mask.flatten(1)
    n = q.shape[-1]
    k = (n + 99) // 100
    cutoff = q.topk(k, sorted=False).values.amin(-1, keepdim=True)
    over = q > cutoff
    equal = q == cutoff
    # Symmetric attribution at ties, with the same top-k sum as the objective.
    indicator = over + (k - over.sum(-1, keepdim=True)) * equal / equal.sum(
        -1, keepdim=True
    )
    weighted = 0.5 * q * (1 / n + indicator / k)
    return (
        torch.stack(
            (
                weighted.sum(),
                (weighted * m).sum(),
                (0.5 * q * indicator * (1 / n + 1 / k)).sum(),
                q.sum(),
                (q * m).sum(),
                m.sum(),
                q.new_tensor(q.numel()),
                q.new_tensor(len(r)),
            )
        )
        .double()
        .cpu()
        .numpy()
    )


def observe(res, mask, last, old_mask):
    r = res if last is None else torch.cat([last, res])
    m = mask if old_mask is None else torch.cat([old_mask, mask])
    return np.stack(
        [
            pixels(res, mask),
            pixels(res.diff(dim=-1) * 0.5, (mask[:, :, :-1] + mask[:, :, 1:]) * 0.5),
            pixels(res.diff(dim=-2) * 0.5, (mask[:, :-1] + mask[:, 1:]) * 0.5),
            pixels(r.diff(dim=0) * 0.5, (m[:-1] + m[1:]) * 0.5),
        ]
    )


def describe(group):
    loss = group[:, :3] / group[:, 7:8]
    total, region, worst = loss.mean(0)
    _, _, _, se, region_se, area, count, _ = group[0]
    return dict(
        loss=float(total),
        region_pct=float(100 * region / total),
        worst_pct=float(100 * worst / total),
        area_pct=float(100 * area / count),
        rgb_loss_pct=float(100 * loss[0, 1] / loss[0, 0]),
        rgb_mse_pct=float(100 * region_se / se),
        region_rmse_255=float(255 * np.sqrt(region_se / area)),
        complement_rmse_255=float(255 * np.sqrt((se - region_se) / (count - area))),
    )


@torch.inference_mode()
def audit(a):
    data = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(data, trunk, prefix)
    hs = [one_trunk(trunk, it) for it in items]
    del trunk
    dc = DisplayCodec(a.decoder, "cuda")
    results = {}
    for path in a.head:
        if str(path) == "codec":
            name = "codec"
            net = None
            step = None
        else:
            ck = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
            step = ck.get("step")
            del ck
            name = str(path)
            net = load_head(path)
        last = old_mask = None
        totals = np.zeros((4, 8))
        early = np.zeros_like(totals)
        for i, it in enumerate(items):
            gt = it[4].float() / 255
            if net is None:
                pred = dc.decode(it[3].float())
            else:
                with amp():
                    cond = net.prepare(hs[i], it[2])
                pred = dc.decode(advance(net, cond, draw(it, 7050 + i), 2, 2))
            res = pred - gt
            mask = torch.zeros_like(res[:, 0])
            (ys, xs), active = hand_region(data[0], gt)
            if i < 17:
                mask[1:, ys, xs] = active
            contributions = observe(res, mask, last, old_mask)
            totals += contributions
            if i < 17:
                early += contributions
            last = res[-1:]
            old_mask = mask[-1:]
            if i == 9:
                spot = torch.zeros_like(mask[3:])
                spot[
                    :, ys.start + 42 : ys.start + 45, xs.start + 50 : xs.start + 57
                ] = 1
                vals = pixels(res[3:], spot)
                fingertip = dict(
                    frame=251,
                    pixels=int(vals[5]),
                    rgb_loss_pct=float(100 * vals[1] / vals[0]),
                    rgb_mse_pct=float(100 * vals[4] / vals[3]),
                    rmse_255=float(255 * np.sqrt(vals[4] / vals[5])),
                )
        assert int(totals[0, 5]) == 196605
        row = dict(
            step=step,
            all_288_frames=describe(totals),
            first_68_frames=describe(early),
            fixed_finger_gap=fingertip,
        )
        results[name] = row
        a.out.write_text(json.dumps(results, indent=2))
        print(name, step, row["first_68_frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clip", "trunk", "decoder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("head", nargs="+", type=Path)
    torch.set_num_threads(1)
    audit(p.parse_args())
