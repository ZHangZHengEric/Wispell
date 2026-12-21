"""Measure contributions of signed RGB frame differences at the two training nodes."""

import argparse
import json
from pathlib import Path

import torch
from lpips import LPIPS

from fit_dit_clip import (
    DisplayCodec,
    FrozenTrunk,
    RawConditionReadout,
    advance,
    amp,
    build,
    changing_pixels,
    draw,
    hand_region,
    live_inputs,
    one_trunk,
    temporal_velocity_mse,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clip", "trunk", "decoder", "perceptual", "head", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.hub.set_dir(str(a.perceptual))
    clips = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    net, _ = build("dit", "direct_velocity", gate_state=True)
    net.raw_condition_readout = RawConditionReadout()
    ck = torch.load(a.head, weights_only=True, mmap=True, map_location="cpu")
    net.load_state_dict(ck["model"])
    net = net.cuda().eval().requires_grad_(False)
    params = [net.velocity_phase.weight, net.raw_condition_readout.readout]
    for param in params:
        param.requires_grad_(True)
    dc = DisplayCodec(a.decoder, "cuda")
    for module in (dc.codec, dc.refine):
        module.eval().requires_grad_(False)
    perceptual = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    totals, grads = {}, []
    for i, item in enumerate(items):
        gt = item[4].float() / 255
        previous = clips[0]["frames"][4 * i + 3].cuda()
        active = changing_pixels(gt, previous)
        (ys, xs), _ = hand_region(clips[0], gt)
        with torch.no_grad(), amp():
            cond = net.prepare(hidden[i], item[2])
        for node in (0, 1):
            t = node / 2
            eps = draw(item, 13200000 + 2 * i + node)
            state = advance(net, cond, eps, 2, node)
            probe = i % 4 == 1
            with torch.set_grad_enabled(probe), amp():
                v = net(cond, state, eps.new_tensor([t]), eps)
                rgb = dc.decode(state + (1 - t) * v)
                flow = temporal_velocity_mse(v, (item[3].float() - state) / (1 - t), 4)[
                    0
                ]
                err = (rgb.float() - gt).abs().mean(1)
                pix = err.mean() + (err * active).sum() / err[:, ys, xs].numel()
                lp = 0.05 * perceptual(rgb, gt, normalize=True).mean()
                de = (rgb.float().diff(dim=0) - gt.diff(dim=0)).abs().mean(1)
                dl = de.mean()
                moving = (de * active[1:]).mean()
                hand = (de[:, ys, xs] * active[1:, ys, xs]).sum() / de.numel()
                loss = flow + pix + lp + dl
            row = dict(
                total=loss,
                weighted_pixel_l1=pix,
                flow=flow,
                perceptual=lp,
                delta=dl,
                delta_moving=moving,
                delta_moving_box=hand,
                active_area=active[1:].float().mean(),
            )
            for name, value in row.items():
                totals[name] = totals.get(name, 0.0) + value.detach().item()
            if probe:

                def g(value):
                    return [
                        x.detach().flatten().float()
                        for x in torch.autograd.grad(value, params, retain_graph=True)
                    ]

                full, delta, dynamic, box = (g(v) for v in (loss, dl, moving, hand))
                for j, layer in enumerate(("velocity_phase", "raw_condition")):
                    ref = full[j]
                    stats = {}
                    for label, grad in (
                        ("delta", delta[j]),
                        ("moving", dynamic[j]),
                        ("moving_box", box[j]),
                    ):
                        stats[label] = dict(
                            norm_over_total=(grad.norm() / ref.norm()).item(),
                            projection=((grad * ref).sum() / ref.square().sum()).item(),
                        )
                    grads.append(dict(block=i, node=node, layer=layer, terms=stats))
    a.out.write_text(
        json.dumps(
            dict(
                nodes=2 * len(items),
                checkpoint=str(a.head),
                sums=totals,
                gradients=grads,
            ),
            indent=2,
        )
    )
    print(
        {
            k: round(v / totals["total"], 5)
            for k, v in totals.items()
            if k != "active_area"
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
