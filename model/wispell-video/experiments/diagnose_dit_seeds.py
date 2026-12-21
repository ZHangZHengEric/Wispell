"""Separate output variation under sampling noise from a fixed DiT readout's limits."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build
from profile_train_edges import luminance, measure, select_edges
from run_head_factorial import amp, generator, one_trunk
from score_sharp_packet import DisplayCodec


def rgb8(pixels):
    return pixels.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def final_grid(net, cond, eps, steps=2):
    state = eps
    with amp():
        for i in range(steps):
            state = state + (1 / steps) * net(
                cond, state, eps.new_tensor([i / steps]), eps
            )
    return state


def ideal_last_step(actual, truth, basis):
    # During the last Euler step the predicted velocity's learned part is
    # multiplied by a scalar. Arbitrary final features can therefore correct
    # exactly the component in the last convolution's column space (in FP32).
    delta = (truth - actual).reshape(-1, 256)
    return actual + ((delta @ basis) @ basis.T).reshape_as(actual)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "trunk", "decoder"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(
        args.baseline / "blocks.pt", mmap=True, weights_only=True, map_location="cpu"
    )
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    dc = DisplayCodec(args.decoder, "cuda")
    ck = torch.load(
        args.candidate / "D/checkpoint-1024.pt",
        mmap=True,
        weights_only=True,
        map_location="cpu",
    )
    net, _ = build("dit", "subpixel")
    net.load_state_dict(ck["model"])
    net.cuda().eval()
    weight = net.output[-1].weight[:, :, 0, 0].to(torch.bfloat16).float()
    basis, r = torch.linalg.qr(weight)
    assert r.diag().abs().min() > 1e-6
    seed_count = 8
    extra_steps = (1, 4, 8)
    labels = (
        [f"seed{k}" for k in range(seed_count)]
        + ["ideal", "codec"]
        + [f"steps{k}" for k in extra_steps]
    )
    sse = {k: 0.0 for k in labels}
    widths = {k: [] for k in labels}
    recovered = {k: [] for k in labels}
    variance = 0.0
    n = 0
    static_variance = 0.0
    static_sse = 0.0
    static_n = 0
    static_error = {
        key: 0.0
        for key in ("seed0", "ideal", "codec", *(f"steps{k}" for k in extra_steps))
    }
    outdir = args.candidate / "seed-diagnosis"
    outdir.mkdir(exist_ok=True)
    for i, clip in enumerate(clips):
        x, y, right, bottom = [
            round(v * k)
            for v, k in zip(clip["spec"]["relative_box"], (1024, 576, 1024, 576))
        ]
        all_frames = {key: [] for key in labels}
        original = clip["frames"][4:, :, y:bottom, x:right].permute(0, 2, 3, 1).numpy()
        selected = select_edges(original)
        if i == 0:
            static_source = clip["frames"][4:, :, 124:442, 45:301].float().mean(1)
            dx = (static_source[:, 1:-1, 2:] - static_source[:, 1:-1, :-2]) / 2
            dy = (static_source[:, 2:, 1:-1] - static_source[:, :-2, 1:-1]) / 2
            g = torch.stack((dx, dy), -1)
            static_mask = (
                (g.mean(0).norm(dim=-1) >= 20)
                & ((g - g.mean(0)).norm(dim=-1).amax(0) <= 8)
            ).cuda()
        for j in range(17):
            idx = i * 17 + j
            item = items[idx]
            with amp():
                cond = net.prepare(one_trunk(trunk, item), item[2])
            gt = item[4].float() / 255
            target = gt[:, :, y:bottom, x:right]
            mask = target.mean(1).diff(dim=0).abs() >= 5 / 255
            n += int(mask.sum())
            outs = []
            static_out = []
            for k in range(seed_count):
                eps = (
                    torch.randn(
                        item[3].shape,
                        device="cuda",
                        generator=generator(7050 + idx + 10000 * k),
                    )
                    * 0.5
                )
                z = final_grid(net, cond, eps)
                image = dc.decode(z)
                outs.append(image[:, :, y:bottom, x:right])
                if i == 0:
                    static_out.append(image[:, :, 125:441, 46:300][:, :, static_mask])
                if k == 0:
                    first = image
                    step_images = {
                        f"steps{s}": dc.decode(final_grid(net, cond, eps, s))
                        for s in extra_steps
                    }
                    ideal = dc.decode(ideal_last_step(z, item[3].float(), basis))
            codec = dc.decode(item[3])
            stack = torch.stack(outs)
            variance += (
                stack.var(0, unbiased=True)
                .mean(1)[1:][mask]
                .sum(dtype=torch.float64)
                .item()
            )
            if i == 0:
                so = torch.stack(static_out)
                st = gt[:, :, 125:441, 46:300][:, :, static_mask]
                static_variance += so.var(0).sum(dtype=torch.float64).item()
                static_sse += (so - st).square().mean(0).sum(dtype=torch.float64).item()
                static_n += st.numel()
                for key, img in (
                    ("seed0", first),
                    ("ideal", ideal),
                    ("codec", codec),
                    *step_images.items(),
                ):
                    residual = img[:, :, 125:441, 46:300][:, :, static_mask] - st
                    static_error[key] += (
                        residual.square().sum(dtype=torch.float64).item()
                    )
                if j == 9:
                    crops = {
                        key: rgb8(img[:, :, 194:314, 56:206])[3]
                        for key, img in (
                            ("original", gt),
                            ("seed0", first),
                            ("seed7", image),
                            ("ideal", ideal),
                            ("codec", codec),
                        )
                    }
                    np.savez_compressed(outdir / "tripod.npz", **crops)
            outputs = [
                *outs,
                ideal[:, :, y:bottom, x:right],
                codec[:, :, y:bottom, x:right],
                *(img[:, :, y:bottom, x:right] for img in step_images.values()),
            ]
            for key, im in zip(labels, outputs):
                sse[key] += (
                    (im - target).square().mean(1)[1:][mask].double().sum().item()
                )
                all_frames[key].append(rgb8(im))
        for key, frames in all_frames.items():
            rgb = np.concatenate(frames)
            measured = measure(luminance(rgb), selected)
            widths[key].extend(measured[0])
            recovered[key].extend(measured[3])
        if i == 0:
            frames = {
                key: np.concatenate(all_frames[key])
                for key in ("seed0", "seed1", "seed2", "ideal", "codec")
            }
            np.savez_compressed(outdir / "example.npz", original=original, **frames)
    result = {
        k: dict(
            hand_psnr_db=10 * math.log10(n / sse[k]),
            edge_width=float(np.median(widths[k])),
            recovery=float(np.mean(recovered[k])),
        )
        for k in labels
    }
    mean_sse = np.mean([sse[k] for k in labels[:seed_count]])
    for key, value in static_error.items():
        result[key]["tripod_psnr_db"] = 10 * math.log10(static_n / value)
    result["variation"] = dict(
        motion_pixels=n,
        noise_mse_fraction=float(variance / mean_sse),
        static_edge_noise_mse_fraction=static_variance / static_sse,
        per_seed_hand_rms_u8=255 * math.sqrt(variance / n),
        per_seed_static_rms_u8=255 * math.sqrt(static_variance / static_n),
    )
    print(result, flush=True)
    (outdir / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
