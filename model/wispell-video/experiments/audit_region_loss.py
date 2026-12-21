"""Measure regional contributions to the actual two-node training objective."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lpips import LPIPS

from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw
from fit_dit_clip import changing_pixels, temporal_velocity_mse
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import RawConditionReadout, build
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec


def activity_masks(gt, previous, box, stable):
    active = changing_pixels(gt, previous)
    crop = torch.zeros_like(active)
    ys, xs = box
    crop[:, ys, xs] = True
    return ~active & stable, ~active & ~stable, active & crop, active & ~crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "trunk", "decoder", "perceptual", "head", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.perceptual))
    clips = torch.load(args.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    net, _ = build("dit", "direct_velocity", gate_state=True)
    net.raw_condition_readout = RawConditionReadout()
    ck = torch.load(args.head, mmap=True, weights_only=True, map_location="cpu")
    net.load_state_dict(ck["model"])
    weight = ck["config"]["temporal_error_weight"]
    net = net.cuda().eval().requires_grad_(False)
    params = [net.velocity_phase.weight, net.raw_condition_readout.readout]
    for p in params:
        p.requires_grad_(True)
    dc = DisplayCodec(args.decoder, "cuda")
    for module in (dc.codec, dc.refine):
        module.eval().requires_grad_(False)
    lp = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    # Rows are disjoint regions. Columns are pixel count, L1 sum, squared error sum.
    regions = (
        "stable_entire_clip",
        "currently_quiet",
        "changing_in_box",
        "changing_elsewhere",
    )
    totals = {scope: np.zeros((len(regions), 3)) for scope in ("first17", "all72")}
    lows, highs = [], []
    for batch in clips[0]["frames"][3:].split(8):
        lum = batch.cuda().float().mean(1)
        lows.append(lum.amin(0))
        highs.append(lum.amax(0))
    stable = torch.stack(highs).amax(0) - torch.stack(lows).amin(0) <= 10
    grads = []
    for i, item in enumerate(items):
        gt = item[4].float() / 255
        box, _ = hand_region(clips[0], gt)
        masks = activity_masks(gt, clips[0]["frames"][4 * i + 3].cuda(), box, stable)
        assert sum(int(m.sum()) for m in masks) == gt[:, 0].numel()
        with torch.no_grad(), amp():
            cond = net.prepare(hidden[i], item[2])
        for node in (0, 1):
            t = node * 0.5
            eps = draw(item, 13200000 + 2 * i + node)
            state = advance(net, cond, eps, 2, node)
            measure_grad = i % 4 == 1
            with torch.set_grad_enabled(measure_grad), amp():
                v = net(cond, state, eps.new_tensor([t]), eps)
                rgb = dc.decode(state + (1 - t) * v)
                err = rgb.float() - gt
                ae = err.abs().mean(1)
                se = err.detach().square().mean(1)
                components = [(ae * m).mean() for m in masks]
                counts = np.asarray(
                    [
                        [
                            m.sum().item(),
                            a.detach().item() * ae.numel(),
                            se[m].double().sum().item(),
                        ]
                        for m, a in zip(masks, components)
                    ]
                )
                totals["all72"] += counts
                if i < 17:
                    totals["first17"] += counts
                if measure_grad:
                    target = (item[3].float() - state) / (1 - t)
                    flow = temporal_velocity_mse(v, target, weight)[0]
                    l1 = ae.mean()
                    loss = flow + l1 + 0.05 * lp(rgb, gt, normalize=True).mean()

                    def derivatives(value):
                        return [
                            g.detach().float().flatten()
                            for g in torch.autograd.grad(
                                value, params, retain_graph=True
                            )
                        ]

                    parts = [derivatives(a) for a in components]
                    all_grad = derivatives(loss)
                    for k, layer in enumerate(("velocity_phase", "raw_condition")):
                        g = torch.stack([part[k] for part in parts])
                        pix = g.sum(0)
                        total = all_grad[k]
                        grads.append(
                            dict(
                                block=i,
                                node=node,
                                layer=layer,
                                pixel_projection=(
                                    (g * pix).sum(1)
                                    / pix.square().sum().clamp_min(1e-30)
                                ).tolist(),
                                full_projection=(
                                    (g * total).sum(1)
                                    / total.square().sum().clamp_min(1e-30)
                                ).tolist(),
                                norm_over_pixel=(
                                    g.norm(dim=1) / pix.norm().clamp_min(1e-15)
                                ).tolist(),
                            )
                        )
    report = {
        "regions": regions,
        "sampled_nodes": len(items) * 2,
        "weight": weight,
        "regional_sums": {k: v.tolist() for k, v in totals.items()},
        "gradients": grads,
    }
    args.out.write_text(json.dumps(report, indent=2))
    for key, values in totals.items():
        print(key, (values / values.sum(0)).round(4).tolist())


if __name__ == "__main__":
    main()
