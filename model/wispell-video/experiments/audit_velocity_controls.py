"""Fixed-checkpoint controls for initial-noise carryover and final-readout expressivity."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from audit_velocity_trajectory import hand_region
from diagnose_dit_seeds import final_grid
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build, planes, grid
from run_head_factorial import amp, one_trunk, generator
from score_sharp_packet import DisplayCodec


def subcells(z):
    return F.pixel_unshuffle(planes(z), 2).permute(0, 2, 3, 1).contiguous()


def pack(rows):
    return grid(F.pixel_shuffle(rows.permute(0, 3, 1, 2), 2))


def progress(net, trunk, items, folder):
    results = {}
    for step in (128, 512, 1024):
        ck = torch.load(
            folder / f"checkpoint-{step}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        assert ck["step"] == step and ck["readout"] == "direct_velocity"
        net.load_state_dict(ck["model"])
        del ck
        error = defaultdict(float)
        with amp():
            for i, item in enumerate(items):
                truth = item[3].float()
                rng = generator(131400 + i)
                random_t = (
                    (torch.rand(1, device="cuda", generator=rng) - 0.25) / 0.75
                ).clamp_min(0)
                eps = torch.randn(truth.shape, device="cuda", generator=rng) * 0.5
                cond = net.prepare(one_trunk(trunk, item), item[2])
                for label, t in (
                    ("mixture", random_t),
                    ("zero", eps.new_tensor([0.0])),
                    ("half", eps.new_tensor([0.5])),
                    ("late", eps.new_tensor([0.875])),
                ):
                    z = torch.lerp(eps, truth, t)
                    error[label] += (
                        (net(cond, z, t, eps) - (truth - eps)).square().mean().item()
                    )
        results[step] = {k: v / len(items) for k, v in error.items()}
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("blocks", "checkpoint", "trunk", "decoder", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("noise2", "noise8", "oracle", "progress"))
    args = p.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(args.blocks, map_location="cpu", mmap=True, weights_only=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    net, _ = build("dit", "direct_velocity")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    assert ck["readout"] == "direct_velocity" and ck["step"] == 1024
    net.load_state_dict(ck["model"])
    del ck
    net.cuda().eval().requires_grad_(False)
    if args.mode == "progress":
        result = progress(net, trunk, items, args.checkpoint.parent)
        args.output.write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return
    dc = DisplayCodec(args.decoder, "cuda")
    oracle = args.mode == "oracle"
    steps = 2 if oracle else int(args.mode[5:])

    def draw(item, cond, seed):
        eps = torch.randn(item[3].shape, generator=generator(seed), device="cuda") * 0.5
        return eps, final_grid(net, cond, eps, steps)

    stats = torch.zeros(
        (3, 1024, 1024) if oracle else (3, 2, 1024), device="cuda", dtype=torch.float64
    )
    for i, item in enumerate(items):
        with amp():
            cond = net.prepare(one_trunk(trunk, item), item[2])
        if oracle:
            _, z = draw(item, cond, 7050 + i)
            rows = subcells(item[3].float() - z).reshape(-1, 1024)
            stats[i // 17] += (rows.T @ rows).double()
        else:
            eps, z = draw(item, cond, 47050 + i)
            eps2, z2 = draw(item, cond, 97050 + i)
            de = eps - eps2
            stats[i // 17, 0] += de.square().sum((0, 1, 2), dtype=torch.float64)
            stats[i // 17, 1] += (de * (z - z2)).sum((0, 1, 2), dtype=torch.float64)
    if oracle:
        learned = torch.linalg.qr(
            net.velocity_phase.weight[:, :, 0, 0].bfloat16().float()
        ).Q
        assert learned.shape == (1024, 768)
    result = {}
    sums = defaultdict(float)
    count = total = 0
    for clip_no in range(3):
        fit = stats.sum(0) - stats[clip_no]
        if oracle:
            best = torch.linalg.eigh(fit).eigenvectors[:, -768:].float()
        else:
            gain = (fit[1] / fit[0]).float()
            result[f"gain_rms_{clip_no}"] = float(gain.square().mean().sqrt())
        for j in range(17):
            i = 17 * clip_no + j
            item = items[i]
            with amp():
                cond = net.prepare(one_trunk(trunk, item), item[2])
            eps, z = draw(item, cond, 7050 + i)
            truth = item[3].float()
            variants = {"sample": z}
            if oracle:
                delta = subcells(truth - z)
                for name, q in (("actual_readout", learned), ("crossfit_basis", best)):
                    variants[name] = z + pack((delta @ q) @ q.T)
                variants["codec"] = truth
            else:
                variants["subtract_fit"] = z - eps * gain
            rgb = item[4].float() / 255
            (ys, xs), mask = hand_region(clips[clip_no], rgb)
            count += int(mask.sum())
            total += rgb.numel() // 3
            for k, output in variants.items():
                err = (dc.decode(output) - rgb).square().mean(1)
                sums[k + "_hand"] += (
                    err[1:, ys, xs][mask].sum(dtype=torch.float64).item()
                )
                sums[k + "_all"] += err.sum(dtype=torch.float64).item()
                sums[k + "_latent"] += (output - truth).square().mean().item()
    assert count == 536220
    for k in variants:
        result[k] = dict(
            hand_db=10 * math.log10(count / sums[k + "_hand"]),
            all_db=10 * math.log10(total / sums[k + "_all"]),
            latent_mse=sums[k + "_latent"] / 51,
        )
    print(args.mode, result, flush=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
