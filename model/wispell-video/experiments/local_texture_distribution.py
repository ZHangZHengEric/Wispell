"""Compare local four-frame feature projections with and without exact spatial correspondence."""

import statistics

import torch
from torch.nn import functional as F


def neighborhoods(value, tile, offset):
    h, w = value.shape[-2:]
    top, left = offset
    padded = F.pad(
        value, (left, (-w - left) % tile, top, (-h - top) % tile), mode="replicate"
    )
    b, c, ph, pw = padded.shape
    return (
        padded.reshape(b, c, ph // tile, tile, pw // tile, tile)
        .permute(0, 1, 2, 4, 3, 5)
        .flatten(-2)
    )


def local_feature_distance(metric, pred, gt, weights, step, objective):
    if objective not in ("aligned", "distribution"):
        raise ValueError("unknown feature correspondence")
    device = pred.device
    rng = torch.Generator(device=device).manual_seed(35423 + step)
    source = metric.scaling_layer(2 * pred[0] - 1)
    target = metric.scaling_layer(2 * gt[0] - 1)
    total = pred.new_zeros(())
    for layer, tile in ((metric.net.slice1, 8), (metric.net.slice2, 4)):
        source = layer(source)
        with torch.no_grad():
            target = layer(target)
            frames, channels, h, w = target.shape
            if frames != 4:
                raise ValueError("expected four frames per training block")
            directions = torch.randn(16, frames, channels, device=device, generator=rng)
            # Half the projections measure individual frames and half measure
            # ordered four-frame features at the same source position.
            dirs = directions[:8].reshape(4, 2, 4, channels)
            dirs.mul_(torch.eye(4, device=device)[:, None, :, None])
            kernels = F.normalize(directions.flatten(1), dim=1)[:, :, None, None]
            scale = target.square().mean().clamp_min(1e-4).sqrt()
            offset = ((3 * step) % tile, (5 * step + 1) % tile)
            target_proj = F.conv2d(
                target.reshape(1, frames * channels, h, w) / scale, kernels
            )
            truth = neighborhoods(target_proj, tile, offset)
            if objective == "distribution":
                truth = truth.sort(dim=-1).values
            mass = neighborhoods(
                F.interpolate(weights, size=(h, w), mode="area"), tile, offset
            ).mean(-1)
            mass = mass / mass.sum()
        features = F.conv2d(source.reshape(1, frames * channels, h, w) / scale, kernels)
        observed = neighborhoods(features, tile, offset)
        if objective == "distribution":
            observed = observed.sort(dim=-1).values
        total = (
            total + 0.5 * ((observed - truth).abs().mean((1, -1)) * mass[:, 0]).sum()
        )
    return total


def calibrate_texture(metric, net, dc, data, state, objective):
    from fit_full_frame_coverage import weight_map
    from native_transport import apply_head

    ratios = []
    for j in (1, 7, 14, 20, 27, 32, 39, 48):
        code, h, z, target, origin = data[j]
        gt = target.cuda().float()[None] / 255
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            code, h, z = (v.cuda().clone() for v in (code, h, z))
            grid = apply_head(net, dc, h, z, code, code.new_zeros(1, 2), state)
            pixels = dc.decode(grid).reshape_as(gt)
        pixels = pixels.detach().requires_grad_(True)
        weights = weight_map(gt, origin, "full")
        l1 = (pixels - gt).abs().mean((1, 2))
        lp = metric(pixels[0], gt[0], normalize=True).mean(0)
        base = ((l1 + 0.05 * lp) * weights[0]).sum()
        aux = local_feature_distance(metric, pixels, gt, weights, j, objective)
        ref_grad = torch.autograd.grad(base, pixels)[0]
        aux_grad = torch.autograd.grad(aux, pixels)[0]
        ratios.append((0.5 * ref_grad.norm() / aux_grad.norm().clamp_min(1e-12)).item())
    return statistics.median(ratios), ratios
