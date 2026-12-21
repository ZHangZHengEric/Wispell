"""Attribute the 12 s DiT fit's RGB losses to regions of the original video."""

import argparse
import json
from pathlib import Path

import torch
from lpips import LPIPS
from torch.nn import functional as F

from audit_hard_pixels import load_head
from fit_dit_clip import (
    DisplayCodec,
    FrozenTrunk,
    advance,
    amp,
    changing_pixels,
    draw,
    hand_region,
    hard_pixel_loss,
    live_inputs,
    luma_neighbor_errors,
    one_trunk,
    recently_stable,
    rgb_delta_l1,
    rgb_power_loss,
    spatial_luma_gradient_l1,
    temporal_velocity_mse,
)


def pixel_density(rgb, gt, weights, cfg):
    """Return an additive spatial attribution, with the correct regional RGB gradient."""
    residual = (rgb.float() - gt).abs()
    e = residual.mean(1)
    mode, mix, scale = (cfg["hard_pixel_" + key] for key in ("mode", "mix", "scale"))
    if mode == "rms":
        weighted_sq = weights * e.square() / weights.mean((-2, -1), keepdim=True)
        rms = weighted_sq.mean((-2, -1), keepdim=True).sqrt().detach()
        # Value allocation follows each pixel's share of the squared error.
        # d sqrt(S)/dS = 1/(2 sqrt(S)); retain the full value in the forward pass.
        allocation = weighted_sq / rms.clamp_min(1e-30)
        hard = (allocation + allocation.detach()) * 0.5
        integral = hard_pixel_loss(e, weights, mode)
    else:
        hard = residual.pow({"mse": 2, "cubic": 3}[mode]).mean(1)
        integral = rgb_power_loss(rgb, gt, mode)
    return (1 - mix) * weights * e + mix * scale * hard, integral


def gradient_stats(gradient, total):
    energy = total.square().sum()
    remainder = total - gradient
    return dict(
        norm_ratio=float(gradient.norm() / energy.sqrt()),
        projection=float(gradient.dot(total) / energy),
        cos_with_remainder=float(F.cosine_similarity(gradient, remainder, dim=0)),
    )


def audit(a):
    cfg = json.loads(a.head.with_name("config.json").read_text())
    assert cfg["region"] == "frame_change" and cfg["arm"] == "raw_endpoint"
    torch.set_num_threads(1)
    torch.hub.set_dir(str(a.perceptual))
    clips = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    clip = clips[0]
    assert len(items) == 72 and clip["spec"]["first_frame"] == 208
    net = load_head(a.head).requires_grad_(False)
    params = [net.velocity_phase.weight, net.raw_condition_readout.readout]
    for p in params:
        p.requires_grad_(True)
    dc = DisplayCodec(a.decoder, "cuda")
    for layer in (dc.codec, dc.refine):
        layer.eval().requires_grad_(False)
    lp = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    rows, probes = [], []
    for i, item in enumerate(items):
        gt = item[4].float() / 255
        active = changing_pixels(gt, clip["frames"][4 * i + 3].cuda())
        # The four-frame lookback includes the current change and three earlier ones.
        first = 4 * i + 4
        luma = clip["frames"][first - 4 : first + 4].cuda().float().div(255).mean(1)
        history = luma.diff(dim=0).abs() >= 5 / 255
        recent_quiet = history.unfold(0, 4, 1).any(dim=-1) & ~active
        (ys, xs), roi_active = hand_region(clip, gt)
        hand = torch.zeros_like(active)
        if i < 17:
            hand[1:, ys, xs] = roi_active
        allocation = active.float()
        if cfg.get("recent_stable_share", 0):
            share = cfg["recent_stable_share"]
            recent_quiet = recently_stable(
                clip["frames"][first - 4 : first + 4].cuda(), active
            )
            allocation = (1 - share) * active + share * cfg[
                "recent_area_ratio"
            ] * recent_quiet
        weights = 1 + allocation * (
            cfg["crop_l1_weight"] * active.numel() / active[:, ys, xs].numel()
        )
        with torch.no_grad(), amp():
            cond = net.prepare(hidden[i], item[2])
        for node in (0, 1):
            t = node / 2
            noise = draw(item, 13200000 + 2 * i + node)
            state = advance(net, cond, noise, 2, node)
            probe = i % 4 == 1 or i < 17
            with torch.set_grad_enabled(probe), amp():
                v = net(cond, state, noise.new_tensor([t]), noise)
                rgb = dc.decode(state + (1 - t) * v)
                flow = temporal_velocity_mse(
                    v, (item[3].float() - state) / (1 - t), cfg["temporal_error_weight"]
                )[0]
                perceptual = cfg["lpips"] * lp(rgb, gt, normalize=True).mean()
                pd, hard = pixel_density(rgb, gt, weights, cfg)
                err = (rgb.float() - gt).abs().mean(1)
                base = (
                    F.l1_loss(rgb, gt)
                    + cfg["crop_l1_weight"]
                    * (err * allocation).sum()
                    / err[:, ys, xs].numel()
                )
                mix = cfg["hard_pixel_mix"]
                pixel = (1 - mix) * base + mix * cfg["hard_pixel_scale"] * hard
                delta_active = gt.mean(1).diff(dim=0).abs() >= 5 / 255
                assert torch.equal(delta_active, active[1:])
                dd = (
                    cfg["rgb_delta_weight"]
                    * (rgb.float().diff(dim=0) - gt.diff(dim=0)).abs().mean(1)
                    * (1 + cfg["rgb_delta_moving_extra"] * delta_active)
                )
                delta = cfg["rgb_delta_weight"] * rgb_delta_l1(
                    rgb, gt, cfg["rgb_delta_moving_extra"]
                )
                torch.testing.assert_close(pd.mean(), pixel, atol=1e-8, rtol=1e-5)
                torch.testing.assert_close(dd.mean(), delta, atol=1e-8, rtol=1e-5)
                if i == 0 and node == 0:
                    for src, ref in [(pd.mean(), pixel), (dd.mean(), delta)]:
                        pair = [
                            torch.autograd.grad(x, rgb, retain_graph=True)[0].float()
                            for x in (src, ref)
                        ]
                        torch.testing.assert_close(
                            pair[0], pair[1], rtol=2e-3, atol=2e-9
                        )
                total = pixel + delta + flow + perceptual
                if cfg.get("spatial_luma_weight", 0):
                    spatial = cfg["spatial_luma_weight"] * spatial_luma_gradient_l1(
                        rgb, gt
                    )
                    total = total + spatial
                parts = dict(
                    pixel=pixel,
                    delta=delta,
                    flow=flow,
                    lpips=perceptual,
                    total=total,
                    plain=err.mean(),
                )
                if cfg.get("spatial_luma_weight", 0):
                    parts["spatial"] = spatial
                    with torch.no_grad():
                        dx, dy = luma_neighbor_errors(rgb.float() - gt)
                        parts["spatial_touching_motion"] = (
                            0.5
                            * cfg["spatial_luma_weight"]
                            * (
                                (dx * (active[..., 1:] | active[..., :-1])).mean()
                                + (dy * (active[:, 1:] | active[:, :-1])).mean()
                            )
                        )
                for name, mask in (
                    ("active", active),
                    ("hand", hand),
                    ("recent_quiet", recent_quiet),
                ):
                    parts.update(
                        {
                            name + "_area": mask.float().mean(),
                            name + "_pixel": (pd * mask).mean(),
                            name + "_delta": (dd * mask[1:]).mean(),
                            name + "_plain": (err * mask).mean(),
                        }
                    )
                if a.recent_area_ratio is not None:
                    # Move a quarter of the extra spatial weight to recently active pixels.
                    # The ratio is measured on the whole clip, so the per-frame budget
                    # can still reach a hand which has just come to a complete stop.
                    assert cfg["hard_pixel_mode"] == "rms"
                    with torch.no_grad():
                        extra = (
                            cfg["crop_l1_weight"]
                            * active.numel()
                            / active[:, ys, xs].numel()
                        )
                        trial_weights = 1 + extra * (
                            0.75 * active + 0.25 * a.recent_area_ratio * recent_quiet
                        )
                        trial, _ = pixel_density(rgb, gt, trial_weights, cfg)
                        parts.update(
                            trial_pixel=trial.mean(),
                            trial_active_pixel=(trial * active).mean(),
                            trial_recent_quiet_pixel=(trial * recent_quiet).mean(),
                            trial_weight=trial_weights.mean(),
                            original_weight=weights.mean(),
                        )
                rows.append(
                    dict(
                        block=i,
                        node=node,
                        **{k: float(x.detach()) for k, x in parts.items()},
                    )
                )
                if probe:

                    def gradient(value):
                        return [
                            g.float().detach().flatten()
                            for g in torch.autograd.grad(
                                value, params, retain_graph=True
                            )
                        ]

                    full = gradient(total)
                    regions = {
                        "active": gradient(
                            parts["active_pixel"] + parts["active_delta"]
                        )
                    }
                    if i < 17:
                        regions["hand"] = gradient(
                            parts["hand_pixel"] + parts["hand_delta"]
                        )
                        # Direction that directly reduces squared RGB error on the scored hand pixels.
                        target = ((rgb.float() - gt).square().mean(1) * hand).mean()
                        goal = gradient(target)
                    for j, key in enumerate(("velocity_readout", "raw_condition")):
                        stats = {
                            k: gradient_stats(g[j], full[j]) for k, g in regions.items()
                        }
                        if i < 17:
                            stats["cosine_to_hand_mse"] = {
                                k: float(F.cosine_similarity(g, goal[j], dim=0))
                                for k, g in (
                                    ("total", full[j]),
                                    ("hand", regions["hand"][j]),
                                    ("remainder", full[j] - regions["hand"][j]),
                                )
                            }
                        probes.append(dict(block=i, node=node, layer=key, **stats))
    a.out.write_text(
        json.dumps(dict(checkpoint=str(a.head), rows=rows, probes=probes), indent=2)
    )
    print(
        f"{a.head.parent.name}: {len(rows)} loss evaluations, {len(probes)} layer probes",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "trunk", "decoder", "perceptual", "head", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--recent-area-ratio",
        type=float,
        help="Clip-wide current / recently active-only area for a frozen 75:25 weight redistribution.",
    )
    audit(parser.parse_args())
