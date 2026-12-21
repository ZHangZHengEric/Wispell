"""Decompose matched two-step reconstruction error across independent initial noises."""

import argparse
import json
import math
from pathlib import Path

import torch
from fit_dit_clip import (
    FrozenTrunk,
    DisplayCodec,
    live_inputs,
    one_trunk,
    amp,
    draw,
    advance,
    static_edges,
    hand_region,
)
from audit_hard_pixels import load_head


@torch.inference_mode()
def audit(a):
    clips = torch.load(a.clip, weights_only=True, map_location="cpu", mmap=True)
    c = clips[0]
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, it) for it in items]
    del trunk
    dc = DisplayCodec(a.decoder, "cuda")
    net = load_head(a.head)
    edge = static_edges(c["frames"][4:])
    seeds = (7050, 107050, 207050, 307050)
    sums = {}
    counts = {}
    # Cross-seed covariance measures how much independent seed variation enters the
    # endpoint along the matching latent channel (summed over native grid sites).
    latent = torch.zeros(3, 1024, device="cuda", dtype=torch.float64)
    for i, it in enumerate(items):
        gt = it[4].float() / 255
        (ys, xs), mask = hand_region(c, gt)
        with amp():
            cond = net.prepare(hidden[i], it[2])
        eps = torch.cat([draw(it, s + i) for s in seeds], 0)
        zs = torch.cat([advance(net, cond, v[None], 2, 2) for v in eps], 0)
        p = torch.stack([dc.decode(z[None]) for z in zs])
        mean = p.mean(0)
        dz = zs - zs.mean(0)
        dn = eps - eps.mean(0)
        for v, out in zip((dz * dn, dz.square(), dn.square()), latent):
            out.add_(v.sum((0, 1, 2), dtype=torch.float64))
        variance = (p - mean).square().mean((0, 2))
        mse = (p - gt).square().mean((0, 2))
        bias = (mean - gt).square().mean(1)
        codec = (dc.decode(it[3].float()) - gt).square().mean(1)
        fields = dict(total=mse, variance=variance, mean_prediction=bias, codec=codec)
        for name, m in fields.items():
            masks = {"full": m, "edge": m[:, edge]}
            if i < 17:
                masks["hand"] = m[1:, ys, xs][mask]
            for part, x in masks.items():
                key = (name, part)
                sums[key] = sums.get(key, 0) + float(x.sum(dtype=torch.float64))
                counts[key] = counts.get(key, 0) + x.numel()
    rows = {}
    for part in ("full", "hand", "edge"):
        vals = {name: sums[name, part] / counts[name, part] for name in fields}
        assert math.isclose(
            vals["total"], vals["variance"] + vals["mean_prediction"], rel_tol=1e-5
        )
        rows[part] = dict(
            single_seed_mean_psnr=-10 * math.log10(vals["total"]),
            four_seed_average_psnr=-10 * math.log10(vals["mean_prediction"]),
            sample_variance_pct=100 * vals["variance"] / vals["total"],
            estimated_population_variance_pct=100
            * len(seeds)
            / (len(seeds) - 1)
            * vals["variance"]
            / vals["total"],
            codec=-10 * math.log10(vals["codec"]),
        )
    covariance, noise_var = latent[0], latent[2]
    rows["latent_seed_coefficient_rms"] = float(
        (covariance / noise_var).square().mean().sqrt()
    )
    rows["latent_seed_explained_variance_pct"] = float(
        100 * (covariance.square() / noise_var).sum() / latent[1].sum()
    )
    a.out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clip", "trunk", "decoder", "head", "out"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    audit(p.parse_args())
