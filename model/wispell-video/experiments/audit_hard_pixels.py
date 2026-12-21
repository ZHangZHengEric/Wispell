"""Calibrate hard-pixel losses and locate the per-frame top 5% of RGB residuals."""

import argparse
import json
from pathlib import Path

import torch
from fit_dit_clip import (
    DisplayCodec,
    RawConditionReadout,
    FrozenTrunk,
    advance,
    amp,
    build,
    changing_pixels,
    draw,
    hand_region,
    hard_pixel_loss,
    live_inputs,
    one_trunk,
    rgb_power_loss,
    static_edges,
    worst_pixel_indices,
)
from score_finger_release import release_selection


def check_gradients():
    # Two frames of widely different brightness must both get a top-k gradient.
    e = torch.stack(
        [torch.arange(1, 41).float(), torch.arange(40, 0, -1).float() / 100]
    ).requires_grad_()
    weights = torch.ones_like(e)
    g = torch.autograd.grad(hard_pixel_loss(e, weights, "top5"), e)[0]
    expected = torch.zeros_like(g)
    expected[0, -2:] = expected[1, :2] = 0.25
    torch.testing.assert_close(g, expected)
    z = torch.zeros_like(e, requires_grad=True)
    assert torch.autograd.grad(hard_pixel_loss(z, weights, "rms"), z)[0].eq(0).all()
    rgb = torch.tensor([0.0, -0.25, 0.5]).reshape(1, 3, 1, 1).requires_grad_()
    for mode, power in (("mse", 2), ("cubic", 3)):
        loss = rgb_power_loss(rgb, torch.zeros_like(rgb), mode)
        torch.testing.assert_close(loss, rgb.new_tensor((0.25**power + 0.5**power) / 3))
        grad = torch.autograd.grad(loss, rgb)[0]
        torch.testing.assert_close(
            grad, power * rgb.sign() * rgb.abs().pow(power - 1) / 3
        )


def load_head(path):
    net, _ = build("dit", "direct_velocity", gate_state=True)
    net.raw_condition_readout = RawConditionReadout()
    ck = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    net.load_state_dict(ck["model"])
    return net.cuda().eval()


@torch.inference_mode()
def audit(a):
    clips = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    net = load_head(a.head)
    reference = (
        load_head(a.compare_head)
        if a.compare_head and a.compare_head != a.head
        else None
    )
    dc = DisplayCodec(a.decoder, "cuda")
    for module in (dc.codec, dc.refine):
        module.eval()
    edge = static_edges(clips[0]["frames"][4:])
    sums = dict(base=0.0, rms=0.0, top5=0.0, mse=0.0, cubic=0.0)
    mae = dict(full=0.0, own_top5=0.0, baseline_top5=0.0, baseline_other95=0.0)
    small = torch.zeros(8, device="cuda", dtype=torch.float64)
    coverage = {}
    first_frame = clips[0]["spec"]["first_frame"] + 4
    assert first_frame == 212 and len(items) == 72
    (ys, xs), _ = hand_region(clips[0], items[0][4].float() / 255)
    original = clips[0]["frames"][4:72, :, ys, xs].permute(0, 2, 3, 1).numpy()
    _, frames, _, visible, displacement = release_selection(original)
    residue, covered_residue = 0.0, 0.0

    def add(name, mask, selected):
        row = coverage.setdefault(name, [0, 0, 0])
        row[0] += int(mask.sum())
        row[1] += int((mask & selected).sum())
        row[2] += int(selected.sum())

    for i, item in enumerate(items):
        truth = item[4].float() / 255
        active = changing_pixels(truth, clips[0]["frames"][4 * i + 3].cuda())
        weights = 1 + active.float() * (
            truth[:, 0].numel() / truth[:, 0, ys, xs].numel()
        )
        with amp():
            cond = net.prepare(hidden[i], item[2])
        # Each training node extrapolates an endpoint using its own sampled noise.
        for node in () if a.compare_head else (0, 1):
            t = node / 2
            eps = draw(item, 13200000 + i * 2 + node)
            state = advance(net, cond, eps, 2, node)
            with amp():
                v = net(cond, state, eps.new_tensor([t]), eps)
                rgb = dc.decode(state + (1 - t) * v)
            error = (rgb.float() - truth).abs().mean(1)
            sums["base"] += (weights * error).mean().item()
            for name in ("rms", "top5"):
                sums[name] += hard_pixel_loss(error, weights, name).item()
            for name in ("mse", "cubic"):
                sums[name] += rgb_power_loss(rgb, truth, name).item()
        noise = draw(item, 7050 + i)
        pred = dc.decode(advance(net, cond, noise, 2, 2))
        error = (pred.float() - truth).abs().mean(1)
        selected = torch.zeros_like(error, dtype=torch.bool).flatten(1)
        inds = worst_pixel_indices(error)
        selected.scatter_(1, inds, True)
        selected = selected.reshape_as(error)
        if a.compare_head:
            channel_error = (pred.float() - truth).abs()
            tiny = (channel_error > 0) & (channel_error <= 1 / 255)
            w = weights[:, None]
            small += torch.stack(
                (
                    tiny.sum(),
                    tiny.new_tensor(channel_error.numel(), dtype=torch.int64),
                    channel_error[tiny].sum(),
                    channel_error.sum(),
                    (channel_error * w * tiny).sum(),
                    (channel_error * w).sum(),
                    (w * tiny).sum(),
                    (w * (channel_error > 0)).sum(),
                )
            ).double()
            ref_inds = inds
            if reference is not None:
                with amp():
                    ref_cond = reference.prepare(hidden[i], item[2])
                ref_rgb = dc.decode(advance(reference, ref_cond, noise, 2, 2))
                ref_inds = worst_pixel_indices((ref_rgb.float() - truth).abs().mean(1))
            flat = error.flatten(1)
            ref_tail = flat.gather(1, ref_inds)
            mae["full"] += flat.mean().item()
            mae["own_top5"] += flat.gather(1, inds).mean().item()
            mae["baseline_top5"] += ref_tail.mean().item()
            mae["baseline_other95"] += (
                (flat.sum() - ref_tail.sum()) / (flat.numel() - ref_tail.numel())
            ).item()
        add("all_changing", active, selected)
        add("static_edges", edge.unsqueeze(0).expand_as(active), selected)
        if i < 17:
            local = torch.zeros_like(active)
            local[:, ys, xs] = active[:, ys, xs]
            add("changing_hand_box_first68", local, selected)
        for f in range(4):
            absolute = first_frame + 4 * i + f
            if frames[0] <= absolute <= frames[-1]:
                j = absolute - frames[0]
                vis = torch.from_numpy(visible[j]).cuda()
                sel = selected[f, ys, xs]
                add("uncovered_finger_background", vis, sel)
                err = (
                    pred[f, :, ys, xs].float().clamp(0, 1).mul(255).round()
                    - item[4][f, :, ys, xs]
                ).permute(1, 2, 0)
                pos = (
                    (err * torch.from_numpy(displacement[j]).to(err))
                    .sum(-1)
                    .clamp_min(0)
                )
                residue += pos[vis].sum().item()
                covered_residue += pos[vis & sel].sum().item()
    result = dict(
        checkpoint=str(a.head),
        coverage=coverage,
        positive_finger_residue_selected=covered_residue / residue if residue else None,
    )
    if a.compare_head:
        result["reference"] = str(a.compare_head)
        result["mae_255"] = {k: v * 255 / len(items) for k, v in mae.items()}
        v = small.tolist()
        result["nonzero_up_to_one_gray"] = dict(
            channel_fraction=v[0] / v[1],
            plain_l1_fraction=v[2] / v[3],
            motion_weighted_l1_fraction=v[4] / v[5],
            motion_weighted_pixel_gradient_l1_fraction=v[6] / v[7],
        )
    else:
        result.update(
            nodes=2 * len(items),
            mean_losses={k: v / (2 * len(items)) for k, v in sums.items()},
            scales={k: sums["base"] / v for k, v in sums.items() if k != "base"},
        )
    a.out.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clip", "trunk", "decoder", "head", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--compare-head", type=Path)
    torch.set_num_threads(1)
    check_gradients()
    audit(p.parse_args())
