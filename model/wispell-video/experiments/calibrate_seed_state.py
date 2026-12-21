"""Paired own-trajectory calibration of the DiT seed table, then its state bypass."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from lpips import LPIPS
import swanlab

from audit_velocity_trajectory import hand_region
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build, GatedStateVelocity, SeedVelocityField
from profile_train_edges import luminance, measure, select_edges
from run_head_factorial import amp, generator, one_trunk
from score_sharp_packet import DisplayCodec

STAGES = ("baseline", "seed", "gate")
CASES = [(2, j) for j in range(2)] + [(8, j) for j in range(8)]
PASSES = 20


class SeedDelta(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.delta = nn.Parameter(table.new_zeros(8, table.shape[-1]))
        self.register_buffer(
            "times",
            torch.arange(len(table), device=table.device) * 8 / len(table),
            persistent=False,
        )

    def forward(self, original):
        return original + SeedVelocityField.interpolate(self.delta, self.times)


def schedule():
    rng = np.random.default_rng(41019)
    # Exactly one exposure to each of the ten (step count, node) pairs per block per cycle.
    for cycle in range(PASSES // len(CASES)):
        assignments = np.stack([rng.permutation(len(CASES)) for _ in range(51)])
        for epoch in range(len(CASES)):
            for idx in rng.permutation(51):
                steps, node = CASES[assignments[idx, epoch]]
                yield int(idx), steps, node


def draw(item, seed):
    return torch.randn(item[3].shape, device="cuda", generator=generator(seed)) * 0.5


def advance(net, cond, eps, steps, count):
    state = eps
    with torch.no_grad(), amp():
        for j in range(count):
            state = state + net(cond, state, eps.new_tensor([j / steps]), eps) / steps
    return state.detach()


def fit(net, items, conditions, dc, lp, stage, params):
    allowed = [name for name, p in net.named_parameters() if p.requires_grad]
    assert len(allowed) == 1 and params is dict(net.named_parameters())[allowed[0]]
    opt = torch.optim.Adam([params], lr=0.025)
    budget = PASSES * 51
    meter = []
    for n, (i, steps, j) in enumerate(schedule(), 1):
        item = items[i]
        cond = conditions[i]
        truth = item[3].float()
        eps = draw(item, 5100000 + n)
        state = advance(net, cond, eps, steps, j)
        t = eps.new_tensor([j / steps])
        lr = (
            0.025 * min(1, n / 32) * (0.1 + 0.45 * (1 + math.cos(math.pi * n / budget)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with amp():
            v = net(cond, state, t, eps)
            flow = (v - (truth - eps)).square().mean()
            rgb = dc.decode(state + (1 - t[:, None, None, None]) * v)
            gt = item[4].float() / 255
            pixel = F.l1_loss(rgb, gt)
            percept = lp(rgb, gt, normalize=True).mean()
            loss = flow + pixel + 0.05 * percept
        loss.backward()
        torch.nn.utils.clip_grad_norm_([params], 1, error_if_nonfinite=True)
        opt.step()
        if stage == "gate":
            with torch.no_grad():
                params.clamp_(0, 1)
        meter.append(
            torch.stack(
                [flow.detach(), pixel.detach(), percept.detach(), loss.detach()]
            )
        )
        if n % 51 == 0:
            vals = torch.stack(meter).mean(0).tolist()
            metrics = {
                f"{stage}/{k}": v
                for k, v in zip(("velocity_mse", "pixel_l1", "lpips", "loss"), vals)
            }
            metrics[f"{stage}/lr"] = lr
            swanlab.log(metrics, step=n + (budget if stage == "gate" else 0))
            print(stage, n, vals, flush=True)
            meter = []
    params.requires_grad_(False)
    assert n == budget


@torch.inference_mode()
def evaluate(net, items, conditions, clips, dc, lp, stage, root, step_counts=(2, 8)):
    result = {}
    for seed in (7050, 107050):
        for steps in step_counts:
            hand_sse = global_sse = 0.0
            n = pixels = 0
            width = []
            found = []
            lp_values = []
            per_clip = []
            for ci, clip in enumerate(clips):
                crops = []
                segment_sse = 0.0
                segment_n = 0
                for j in range(17):
                    i = 17 * ci + j
                    item = items[i]
                    eps = draw(item, seed + i)
                    z = advance(net, conditions[i], eps, steps, steps)
                    image = dc.decode(z)
                    gt = item[4].float() / 255
                    (ys, xs), mask = hand_region(clip, gt)
                    roi = image[:, :, ys, xs]
                    err = (image - gt).square().mean(1)
                    global_sse += err.sum(dtype=torch.float64).item()
                    pixels += err.numel()
                    segment_sse += err[1:, ys, xs][mask].sum(dtype=torch.float64).item()
                    segment_n += int(mask.sum())
                    if seed == 7050:
                        with amp():
                            lp_values.append(
                                lp(roi, gt[:, :, ys, xs], normalize=True).mean().item()
                            )
                        crops.append(
                            roi.mul(255)
                            .round()
                            .byte()
                            .permute(0, 2, 3, 1)
                            .cpu()
                            .numpy()
                        )
                hand_sse += segment_sse
                n += segment_n
                per_clip.append(10 * math.log10(segment_n / segment_sse))
                if seed == 7050:
                    crops = np.concatenate(crops)
                    source = clip["frames"][4:, :, ys, xs].permute(0, 2, 3, 1).numpy()
                    w, _, _, h = measure(luminance(crops), select_edges(source))
                    width.extend(w)
                    found.extend(h)
                    if ci == 0:
                        np.savez_compressed(
                            root / f"{stage}-{steps}.npz", original=source, frames=crops
                        )
            assert n == 536220 and pixels == 51 * 4 * 576 * 1024
            row = dict(
                full_db=10 * math.log10(pixels / global_sse),
                hand_db=10 * math.log10(n / hand_sse),
                by_clip_hand_db=per_clip,
            )
            if width:
                row.update(
                    edge_width=float(np.median(width)),
                    recovered=float(np.mean(found)),
                    hand_lpips=float(np.mean(lp_values)),
                )
            result[f"{seed}-{steps}"] = row
            print("eval", stage, seed, steps, row, flush=True)
    (root / f"{stage}.json").write_text(json.dumps(result, indent=2))
    return result


def save_adapter(root, stage, net, initial, path):
    # Verify that the entire frozen model, plus the seed table during stage two,
    # was identical to its reference. Store absolute table values to avoid drift on reload.
    state = net.state_dict()
    seed_name = "seed_velocity.seed_weights"
    gate_name = "seed_velocity.release"
    params = {k: state[k].detach().cpu() for k in (seed_name, gate_name) if k in state}
    assert torch.isfinite(params[seed_name]).all()
    for k, v in initial.items():
        if k != seed_name:
            assert torch.equal(v, state[k].detach().cpu()), k
    filename = root / f"{stage}-adapter.pt"
    if stage == "gate":
        prior = torch.load(
            root / "seed-adapter.pt", map_location="cpu", weights_only=True
        )
        assert torch.equal(params[seed_name], prior["parameters"][seed_name])
    torch.save(dict(base=str(path), stage=stage, parameters=params), filename)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blocks", "trunk", "decoder", "cache", "checkpoint", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.cache))
    args.out.mkdir(exist_ok=True)
    clips = torch.load(args.blocks, mmap=True, map_location="cpu", weights_only=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    net, _ = build("dit", "direct_velocity")
    ck = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=True)
    assert ck["step"] == 1024 and ck["readout"] == "direct_velocity"
    net.load_state_dict(ck["model"])
    net.cuda().eval().requires_grad_(False)
    dc = DisplayCodec(args.decoder, "cuda")
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    lp = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    with torch.no_grad(), amp():
        conditions = [net.prepare(one_trunk(trunk, item), item[2]) for item in items]
    swanlab.init(
        project="wispell-video",
        name=args.out.parent.name,
        mode="online",
        on_online_error="raise",
        config=dict(
            base="direct_velocity_step1024",
            blocks=51,
            updates_per_stage=PASSES * 51,
            calibration_nodes=CASES,
            noise_seeds=[7050, 107050],
            train_seed_base=5100000,
            max_lr=0.025,
            warmup=32,
            pixel_l1=1,
            lpips=0.05,
            velocity_mse=1,
        ),
    )
    for index, stage in enumerate(STAGES):
        if stage == "seed":
            seed_module = net.seed_velocity
            delta = SeedDelta(seed_module.seed_weights)
            parametrize.register_parametrization(seed_module, "seed_weights", delta)
            fit(net, items, conditions, dc, lp, stage, delta.delta)
            parametrize.remove_parametrizations(
                seed_module, "seed_weights", leave_parametrized=True
            )
            save_adapter(args.out, stage, net, ck["model"], args.checkpoint)
        if stage == "gate":
            old = net.seed_velocity
            new = GatedStateVelocity(1024).cuda().requires_grad_(False)
            missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
            assert list(missing) == ["release"] and not unexpected
            net.seed_velocity = new
            eps = draw(items[0], 9231)
            probe = 0.5 * eps + 0.5 * items[0][3].float()
            with torch.no_grad(), amp():
                v1 = old(probe, probe, eps.new_tensor([0.5]), eps)
                v2 = new(probe, probe, eps.new_tensor([0.5]), eps)
                torch.testing.assert_close(v1, v2, rtol=0, atol=0)
            new.release.requires_grad_(True)
            fit(net, items, conditions, dc, lp, stage, new.release)
            save_adapter(args.out, stage, net, ck["model"], args.checkpoint)
        report = evaluate(net, items, conditions, clips, dc, lp, stage, args.out)
        if stage == "baseline":
            assert abs(report["7050-2"]["hand_db"] - 15.87904) < 0.002
            assert abs(report["7050-8"]["full_db"] - 26.76203) < 0.002
        for steps in (2, 8):
            row = report[f"7050-{steps}"]
            swanlab.log(
                {
                    f"eval/{stage}_{steps}_{key}": row[key]
                    for key in ("full_db", "hand_db", "edge_width", "hand_lpips")
                },
                step=index * PASSES * 51,
            )
    swanlab.finish()


if __name__ == "__main__":
    main()
