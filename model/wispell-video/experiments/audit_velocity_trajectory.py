"""Fixed-weight audit of training-path versus sampled-path velocities and image supervision."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build
from run_head_factorial import amp, generator, one_trunk
from score_sharp_packet import DisplayCodec


def hand_region(clip, frames):
    x, y, r, b = (
        round(v * k)
        for v, k in zip(clip["spec"]["relative_box"], (1024, 576, 1024, 576))
    )
    roi = frames[:, :, y:b, x:r]
    mask = roi.mean(1).diff(dim=0).abs() >= 5 / 255
    return (slice(y, b), slice(x, r)), mask


@torch.inference_mode()
def trajectories(net, trunk, decoder, clips, items):
    err = defaultdict(float)
    latent_err = defaultdict(float)
    count = 0
    solver_gap = defaultdict(float)
    for i, item in enumerate(items):
        cond = net.prepare(one_trunk(trunk, item), item[2])
        truth = item[3].float()
        eps = (
            torch.randn(truth.shape, device="cuda", generator=generator(7050 + i)) * 0.5
        )
        gt = item[4].float() / 255
        (ys, xs), mask = hand_region(clips[i // 17], gt)
        count += int(mask.sum())

        def velocity(state, t):
            return net(cond, state, eps.new_tensor([t]), eps)

        def add_score(label, z):
            im = decoder.decode(z)[:, :, ys, xs]
            err[label] += (
                (im - gt[:, :, ys, xs])
                .square()
                .mean(1)[1:][mask]
                .sum(dtype=torch.float64)
                .item()
            )
            latent_err[label] += (z - truth).square().mean().item()

        state = eps
        path = {}
        for j in range(8):
            t = j / 8
            v = velocity(state, t)
            if j in (0, 2, 4, 6, 7):
                # Score the extrapolated clean endpoint, not an intentionally noisy frame.
                add_score(f"own_{t}", state + (1 - t) * v)
                teacher = torch.lerp(eps, truth, t)
                w = velocity(teacher, t) if j else v
                add_score(f"teacher_{t}", teacher + (1 - t) * w)
                if j:
                    add_score(f"own_straight_readback_{t}", (state - (1 - t) * eps) / t)
                path[j] = state
            state = state + v / 8
        add_score("euler8", state)
        own_end = state
        for j in (4, 6):
            state = torch.lerp(eps, truth, j / 8)
            for k in range(j, 8):
                state = state + velocity(state, k / 8) / 8
            add_score(f"restart_{j / 8}", state)
            # Passive carry: inject the same exact target signal, then follow
            # the pre-recorded own-path velocity updates without responding to it.
            add_score(
                f"passive_{j / 8}", own_end + torch.lerp(eps, truth, j / 8) - path[j]
            )
        state = eps
        for j in range(32):
            state = state + velocity(state, j / 32) / 32
        add_score("euler32", state)
        euler32 = state
        state = eps
        for j in range(16):
            t = j / 16
            mid = state + velocity(state, t) / 32
            state = state + velocity(mid, t + 1 / 32) / 16
        add_score("midpoint16", state)
        for name, other in (("euler8", own_end), ("euler32", euler32)):
            solver_gap[name] += (state - other).square().mean().item()
    assert count == 536220
    return dict(
        pixels=count,
        hand_db={k: 10 * math.log10(count / v) for k, v in err.items()},
        latent_mse={k: v / len(items) for k, v in latent_err.items()},
        solver_rms_gap_relative_to_target_rms_error={
            k: math.sqrt(v / latent_err["midpoint16"]) for k, v in solver_gap.items()
        },
    )


def supervision(net, trunk, decoder, clips, items, perceptual_cache):
    from lpips import LPIPS

    torch.hub.set_dir(str(perceptual_cache))
    perceptual = LPIPS(net="squeeze", verbose=False).eval().requires_grad_(False).cuda()
    weight = net.velocity_phase.weight
    weight.requires_grad_(True)
    sums = defaultdict(float)
    cosines = defaultdict(list)
    for i, item in enumerate(items):
        truth = item[3].float()
        rng = generator(131400 + i)
        t = ((torch.rand(1, generator=rng, device="cuda") - 0.25) / 0.75).clamp_min(0)
        eps = torch.randn(truth.shape, generator=rng, device="cuda") * 0.5
        z = torch.lerp(eps, truth, t[:, None, None, None])
        with amp():
            cond = net.prepare(one_trunk(trunk, item), item[2])
            v = net(cond, z, t, eps)
            pixels = decoder.decode(z + (1 - t[:, None, None, None]) * v)
            gt = item[4].float() / 255
            losses = {
                "flow": (v - (truth - eps)).square().mean(),
                "pixel": F.l1_loss(pixels, gt),
                "lpips": 0.05 * perceptual(pixels, gt, normalize=True).mean(),
            }
            (ys, xs), mask = hand_region(clips[i // 17], gt)
            err = (pixels - gt).abs().mean(1)
            hand = err[1:, ys, xs][mask]
            losses["hand"] = hand.mean()
            sums["pixels"] += err.numel()
            sums["active"] += hand.numel()
            sums["error"] += err.detach().sum().item()
            sums["hand_error"] += hand.detach().sum().item()
            if not hand.numel():
                continue
            grads = {
                k: torch.autograd.grad(term, weight, retain_graph=(k != "hand"))[0]
                .float()
                .flatten()
                for k, term in losses.items()
            }
        grads["total"] = grads["flow"] + grads["pixel"] + grads["lpips"]
        for name, g in grads.items():
            sums[name + "_norm"] += g.norm().item()
            if name != "hand":
                cosines[name].append(
                    F.cosine_similarity(g, grads["hand"], dim=0).item()
                )
    return dict(
        hand_fraction=sums["active"] / sums["pixels"],
        hand_fraction_of_pixel_l1=sums["hand_error"] / sums["error"],
        latest_branch_grad_mean_norm={
            k: sums[k + "_norm"] / len(cosines["total"]) for k in grads
        },
        cosine_with_hand_l1={
            k: dict(
                median=float(np.median(x)),
                negative_count=int((np.array(x) < 0).sum()),
                n=len(x),
            )
            for k, x in cosines.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("blocks", "checkpoint", "trunk", "decoder", "perceptual_cache", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(args.blocks, map_location="cpu", mmap=True, weights_only=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    dc = DisplayCodec(args.decoder, "cuda")
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    net, _ = build("dit", "direct_velocity")
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    assert ck["step"] == 1024 and ck["readout"] == "direct_velocity"
    net.load_state_dict(ck["model"])
    del ck
    net.cuda().eval().requires_grad_(False)
    with amp():
        report = trajectories(net, trunk, dc, clips, items)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    report["supervision"] = supervision(
        net, trunk, dc, clips, items, args.perceptual_cache
    )
    args.out.write_text(json.dumps(report, indent=2))
    print("supervision", report["supervision"], flush=True)


if __name__ == "__main__":
    main()
