"""Measure how each trained velocity branch responds to a known fine-detail correction."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build, grid, planes
from run_head_factorial import amp, generator, one_trunk
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def measure(model, trunk, items, basis):
    # Remove the codec-channel directions that encode spatially constant RGB patches.
    dc = torch.linalg.qr(basis.float().sum(dim=(2, 3))).Q
    totals = defaultdict(lambda: torch.zeros(6, device="cuda", dtype=torch.float64))
    phase = []
    handle = model.velocity_phase.register_forward_hook(
        lambda mod, args, value: phase.append(value)
    )

    def field(cond, z, t, seed):
        with amp():
            v = model(cond, z, t, seed)
        direct = grid(model.expand_subcells(phase.pop(), *z.shape[1:3])).float()
        return v, direct

    try:
        for i, item in enumerate(items):
            with amp():
                cond = model.prepare(one_trunk(trunk, item), item[2])
            truth = item[3].float()
            seed = (
                torch.randn(truth.shape, generator=generator(7050 + i), device="cuda")
                * 0.5
            )
            z = seed
            for j in range(8):
                t = seed.new_tensor([j / 8])
                v, direct = field(cond, z, t, seed)
                if j in (4, 6, 7):
                    target = torch.lerp(seed, truth, j / 8)
                    delta = target - z
                    channels = delta.reshape(-1, 256)
                    fine = planes(delta)
                    centered = fine - F.interpolate(
                        F.avg_pool2d(fine, 2), scale_factor=2, mode="nearest"
                    )
                    detail = {
                        "all": delta,
                        "within_codec_cell": (
                            channels - (channels @ dc) @ dc.T
                        ).reshape_as(delta),
                        "between_four_cells": grid(centered),
                    }
                    for name, dz in detail.items():
                        alt, adirect = field(cond, z + dz, t, seed)
                        dv = alt - v
                        # Subtracting calls to the actual seed path makes the additive initial-noise
                        # term cancel and measures the exact state coefficient used at this t.
                        zero = torch.zeros_like(z)
                        weighted_state = model.seed_velocity(
                            zero, dz, t, zero
                        ) - model.seed_velocity(zero, zero, t, zero)
                        dv_direct = adirect - direct
                        dv_raw = dv - weighted_state - dv_direct
                        end_delta = dz + (1 - t) * dv
                        values = (
                            dz.square(),
                            weighted_state * dz,
                            dv_raw * dz,
                            dv_direct * dz,
                            end_delta * dz,
                            end_delta.square(),
                        )
                        totals[(j / 8, name)] += torch.stack(
                            [x.sum(dtype=torch.float64) for x in values]
                        )
                z = z + v / 8
    finally:
        handle.remove()
    result = {}
    for (t, name), sums in totals.items():
        _, a, raw, direct, projected, energy = (sums / sums[0]).tolist()
        assert abs(projected - (1 + (1 - t) * (a + raw + direct))) < 1e-4
        result.setdefault(str(t), {})[name] = dict(
            fixed_and_adjusted_state_velocity=a,
            learned_cnn_velocity=raw,
            learned_direct_velocity=direct,
            remaining_injected_direction_on_extrapolation=projected,
            norm_ratio_on_extrapolation=energy**0.5,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blocks", "checkpoint", "trunk", "decoder", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(args.blocks, map_location="cpu", mmap=True, weights_only=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    basis = DisplayCodec(args.decoder, "cuda").codec.basis
    model, _ = build("dit", "direct_velocity")
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    assert ck["step"] == 1024 and ck["readout"] == "direct_velocity"
    model.load_state_dict(ck["model"])
    model.cuda().eval().requires_grad_(False)
    result = measure(model, trunk, items, basis)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
