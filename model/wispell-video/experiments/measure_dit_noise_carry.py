"""Measure residual dependence on the initial Gaussian in a fixed two-step DiT."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from diagnose_dit_seeds import rgb8
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build
from profile_train_edges import luminance, measure, select_edges
from run_head_factorial import amp, generator, one_trunk
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "trunk", "decoder"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.candidate / "seed-diagnosis"
    clips = torch.load(
        args.baseline / "blocks.pt", map_location="cpu", mmap=True, weights_only=True
    )
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    dc = DisplayCodec(args.decoder, "cuda")
    net, _ = build("dit", "subpixel")
    ck = torch.load(
        args.candidate / "D/checkpoint-1024.pt",
        mmap=True,
        weights_only=True,
        map_location="cpu",
    )
    net.load_state_dict(ck["model"])
    net.cuda().eval()

    def trajectory(item, cond, seed):
        eps = torch.randn(item[3].shape, device="cuda", generator=generator(seed)) * 0.5
        with amp():
            mid = eps + 0.5 * net(cond, eps, eps.new_tensor([0.0]), eps)
            end = mid + 0.5 * net(cond, mid, eps.new_tensor([0.5]), eps)
        return eps, mid, end

    # Regress paired differences so the scene and any repeatable model bias cancel.
    stats = torch.zeros((3, 3, 1024), dtype=torch.float64, device="cuda")
    for n, item in enumerate(items):
        with amp():
            cond = net.prepare(one_trunk(trunk, item), item[2])
        first = trajectory(item, cond, 47050 + n)
        second = trajectory(item, cond, 97050 + n)
        de = first[0] - second[0]
        for j in range(3):
            stats[n // 17, j] += ((first[j] - second[j]) * de).sum(
                (0, 1, 2), dtype=torch.float64
            )
    sse = {"raw": 0.0, "corrected": 0.0}
    widths = {key: [] for key in sse}
    mse = torch.zeros(2, device="cuda", dtype=torch.float64)
    removed_energy = torch.zeros((), device="cuda", dtype=torch.float64)
    npixels = 0
    amplitudes = []
    for i, clip in enumerate(clips):
        fit = stats.sum(0) - stats[i]
        mid_gain, end_gain = (fit[1:] / fit[0]).float().unbind(0)
        amplitudes.append(
            dict(
                mid_mean=float(mid_gain.mean()),
                end_mean=float(end_gain.mean()),
                mid_rms=float(mid_gain.square().mean().sqrt()),
                end_rms=float(end_gain.square().mean().sqrt()),
            )
        )
        x, y, right, bottom = [
            round(v * k)
            for v, k in zip(clip["spec"]["relative_box"], (1024, 576, 1024, 576))
        ]
        crops = {key: [] for key in sse}
        for j in range(17):
            n = i * 17 + j
            item = items[n]
            with amp():
                cond = net.prepare(one_trunk(trunk, item), item[2])
            eps, _, z = trajectory(item, cond, 7050 + n)
            noise_part = end_gain * eps
            removed_energy += noise_part.square().sum(dtype=torch.float64)
            target = item[4][:, :, y:bottom, x:right].float() / 255
            mask = target.mean(1).diff(dim=0).abs() >= 5 / 255
            npixels += int(mask.sum())
            for k, (key, value) in enumerate(
                (("raw", z), ("corrected", z - noise_part))
            ):
                mse[k] += (value - item[3].float()).square().sum(dtype=torch.float64)
                im = dc.decode(value)[:, :, y:bottom, x:right]
                sse[key] += (
                    (im - target)
                    .square()
                    .mean(1)[1:][mask]
                    .sum(dtype=torch.float64)
                    .item()
                )
                crops[key].append(rgb8(im))
        truth = clip["frames"][4:, :, y:bottom, x:right].permute(0, 2, 3, 1).numpy()
        selected = select_edges(truth)
        for key in crops:
            frames = np.concatenate(crops[key])
            widths[key].extend(measure(luminance(frames), selected)[0])
        if i == 0:
            np.savez_compressed(
                root / "noise-correction.npz",
                **{k: np.concatenate(v) for k, v in crops.items()},
            )
    result = {
        key: dict(
            hand_db=10 * math.log10(npixels / sse[key]),
            edge_width=float(np.median(widths[key])),
        )
        for key in sse
    }
    result.update(
        gain_by_held_out_clip=amplitudes,
        latent_mse_reduction=float(1 - mse[1] / mse[0]),
        linear_noise_energy_over_latent_sse=float(removed_energy / mse[0]),
        sample_noise_std=0.5,
    )
    print(result, flush=True)
    (root / "noise-correction.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
