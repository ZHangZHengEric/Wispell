"""Paired overfits of a 12-second, contiguous training interval."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import swanlab
import torch
from lpips import LPIPS
from torch.nn import functional as F

from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import (
    NativeHistoryDetail,
    RawConditionReadout,
    build,
    planes,
    grid,
)
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec, rgba


def temporal_velocity_mse(estimate, target, weight):
    error = (estimate.float() - target.float()).unflatten(-1, (4, 256))
    shared = error.mean(dim=-2, keepdim=True)
    shared_mse = shared.square().mean()
    variation_mse = (error - shared).square().mean()
    return shared_mse + weight * variation_mse, shared_mse, variation_mse


def motion_sums(predicted, original):
    """RGB changes at the fixed evaluation threshold, within a four-frame block."""
    delta = np.diff(original.astype(np.int16), axis=0)
    active = np.abs(delta.sum(axis=-1)) >= 30
    truth = delta[active].astype(np.float64)
    pred = np.diff(predicted.astype(np.int16), axis=0)[active].astype(np.float64)
    return np.array(
        [(pred * truth).sum(), (pred * pred).sum(), (truth * truth).sum(), active.sum()]
    )


def changing_pixels(gt, previous):
    """Adjacent-frame change at the evaluation threshold, including the block boundary."""
    lum = gt.mean(1)
    prev = torch.cat((previous.float().mean(0, keepdim=True) / 255, lum[:-1]))
    return (lum - prev).abs() >= 5 / 255


def recently_stable(frames, active):
    """Use the three preceding transitions for each target frame, across block edges."""
    lum = frames.float().div(255).mean(1)
    previous_changes = lum[:-1].diff(dim=0).abs() >= 5 / 255
    return previous_changes.unfold(0, 3, 1).any(dim=-1) & ~active


def recent_area_ratio(frames, items):
    """Normalize the extra weight across the clip, including frames with no motion."""
    counts = torch.zeros(2, dtype=torch.int64, device=items[0][4].device)
    quiet = []
    for i, item in enumerate(items):
        first = 4 * i
        source = frames[first : first + 8].to(counts.device)
        active = changing_pixels(item[4].float() / 255, source[3])
        stable = recently_stable(source, active)
        quiet.append(stable)
        counts += torch.stack([active.sum(), stable.sum()])
    current_n, stable_n = counts.tolist()
    if min(current_n, stable_n) == 0:
        raise ValueError(
            "both motion regions must have pixels to split their extra weight"
        )
    return quiet, current_n / stable_n


def proportional_change_weights(gt, previous, active):
    """Distribute the binary mask's weight over the same pixels by RGB change."""
    prev = torch.cat((previous.float().unsqueeze(0) / 255, gt[:-1]))
    magnitude = (gt - prev).abs().mean(1) * active
    return magnitude * (active.sum() / magnitude.sum().clamp_min(1e-12))


def rgb_delta_l1(predicted, target, moving_extra=0.0):
    """Compare signed changes for adjacent decoded frames in the same block."""
    predicted_change = predicted.float().diff(dim=0)
    target_change = target.float().diff(dim=0)
    if moving_extra == 0:
        return F.l1_loss(predicted_change, target_change)
    err = (predicted_change - target_change).abs().mean(1)
    active = target.float().mean(1).diff(dim=0).abs() >= 5 / 255
    return err.mean() + moving_extra * (err * active).mean()


def luma_neighbor_errors(err):
    """Absolute error of the two signed display-luma differences, without padding."""
    luma = 0.2126 * err[:, 0] + 0.7152 * err[:, 1] + 0.0722 * err[:, 2]
    return luma.diff(dim=-1).abs(), luma.diff(dim=-2).abs()


def spatial_luma_gradient_l1(predicted, target):
    dx, dy = luma_neighbor_errors(predicted.float() - target.float())
    return (dx.mean() + dy.mean()) * 0.5


def worst_pixel_indices(error):
    flat = error.detach().flatten(1)
    return flat.topk(max(1, math.ceil(flat.size(1) * 0.05)), sorted=False).indices


def rgb_power_loss(prediction, target, mode):
    """Average the per-channel powered residual across all frames and pixels."""
    residual = prediction.float() - target.float()
    if mode == "mse":
        return residual.square().mean()
    if mode == "cubic":
        return residual.abs().pow(3).mean()
    raise ValueError(f"unknown RGB power loss: {mode}")


def hard_pixel_loss(error, weights, mode, indices=None):
    """Focus on large raw RGB residuals while retaining existing motion weighting."""
    error = error.flatten(1)
    weights = weights.flatten(1)
    if mode == "rms":
        # vector_norm has a zero subgradient for an exactly reconstructed frame.
        return (
            torch.linalg.vector_norm(error * weights.sqrt(), dim=1)
            / weights.sum(1).sqrt()
        ).mean()
    if mode != "top5":
        raise ValueError(f"unknown hard pixel mode: {mode}")
    if indices is None:
        indices = worst_pixel_indices(error)
    selected_weights = weights.gather(1, indices)
    return (
        (selected_weights * error.gather(1, indices)).sum(1) / selected_weights.sum(1)
    ).mean()


@torch.no_grad()
def static_edges(frames):
    lows, highs = [], []
    for x in frames.split(8):
        y = x.cuda().float().mean(1)
        lows.append(y.amin(0))
        highs.append(y.amax(0))
    lo, hi = torch.stack(lows).amin(0), torch.stack(highs).amax(0)
    stable = hi - lo <= 10
    gradient = (lo[:, 1:] - lo[:, :-1]).abs()
    horizontal = F.pad((gradient >= 32) & stable[:, 1:] & stable[:, :-1], (0, 1))
    gradient = (lo[1:] - lo[:-1]).abs()
    vertical = F.pad((gradient >= 32) & stable[1:] & stable[:-1], (0, 0, 0, 1))
    return horizontal | vertical


@torch.inference_mode()
def evaluate(net, hidden, items, clip, dc, edge, out, tag, seed, diagnostics=False):
    basis = dc.codec.basis.flatten(2).sum(2).float()
    constants = torch.linalg.qr(basis).Q
    sums = {}
    motion = {}
    crops, selected = {}, {}
    num = {}
    first_frame = clip["spec"]["first_frame"] + 4

    def add(name, prediction, gt, box, activity, idx):
        error = (prediction - gt).square().mean(1)
        mask_items = {"full": error, "edge": error[:, edge]}
        if idx < 17:
            ys, xs = box
            mask_items["hand"] = error[1:, ys, xs][activity]
            if name in ("model", "codec", "shuffled_condition"):
                totals = motion.setdefault(name, np.zeros(4))
                totals += motion_sums(
                    rgba(prediction[:, :, ys, xs]), rgba(gt[:, :, ys, xs])
                )
        for part, values in mask_items.items():
            key = name + "_" + part
            sums[key] = sums.get(key, 0.0) + values.sum(dtype=torch.float64).item()
            num[key] = num.get(key, 0) + values.numel()
        if (
            (diagnostics or tag in ("0", "2048"))
            and seed == 7050
            and name in ("model", "codec")
            and idx < 17
        ):
            ys, xs = box
            crops.setdefault(name, []).append(rgba(prediction[:, :, ys, xs]))
            if name == "model":
                crops.setdefault("original", []).append(rgba(gt[:, :, ys, xs]))
            if idx == 9:
                selected[name] = rgba(prediction[3:])[0]
                selected["original"] = rgba(gt[3:])[0]

    for i, item in enumerate(items):
        gt = item[4].float() / 255
        truth = item[3].float()
        eps = draw(item, seed + i)
        box, activity = hand_region(clip, gt)
        with amp():
            cond = net.prepare(hidden[i], item[2])
        z = advance(net, cond, eps, 2, 2)
        add("model", dc.decode(z), gt, box, activity, i)
        if diagnostics:
            add("codec", dc.decode(truth), gt, box, activity, i)
            past = item[2][-1][..., -256:].float().repeat(1, 1, 1, 4)
            delta = (past - z).reshape(-1, 256)
            hf = delta - (delta @ constants) @ constants.T
            add(
                "copy_detail_probe",
                dc.decode(z + hf.reshape_as(z)),
                gt,
                box,
                activity,
                i,
            )
            with amp():
                wrong = net.prepare(hidden[(i + len(items) // 2) % len(items)], item[2])
            add(
                "shuffled_condition",
                dc.decode(advance(net, wrong, eps, 2, 2)),
                gt,
                box,
                activity,
                i,
            )
            if net.raw_condition_readout is not None:
                assert cond[4] is hidden[i]
                only_direct_wrong = (*cond[:4], wrong[4])
                add(
                    "shuffled_direct_only",
                    dc.decode(advance(net, only_direct_wrong, eps, 2, 2)),
                    gt,
                    box,
                    activity,
                    i,
                )
    result = {key: 10 * math.log10(num[key] / v) for key, v in sums.items()}
    for name, (cross, pred_sq, truth_sq, active_n) in motion.items():
        if active_n == 0:
            continue
        result[name + "_motion_gain"] = float(cross / truth_sq)
        result[name + "_motion_rms"] = float(math.sqrt(pred_sq / truth_sq))
        result[name + "_motion_cos"] = (
            float(cross / math.sqrt(pred_sq * truth_sq)) if pred_sq else 0.0
        )
    assert num["model_full"] == len(items) * 4 * 576 * 1024
    result["pixels"] = {k: n for k, n in num.items() if k.startswith("model_")}
    if crops:
        np.savez_compressed(
            out / f"samples-{tag}.npz",
            **{k: np.concatenate(v) for k, v in crops.items()},
            **{f"whole_{k}": v for k, v in selected.items()},
            first_frame=first_frame,
        )
    (out / f"scores-{tag}-{seed}.json").write_text(json.dumps(result, indent=2))
    print("eval", tag, seed, result, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("blocks", "trunk", "decoder", "perceptual", "head", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=["straight", "endpoint", "native", "raw_endpoint"])
    p.add_argument("--seed-base", type=int, default=9200000)
    p.add_argument("--paired-check", type=Path)
    p.add_argument("--temporal-error-weight", type=float, default=1.0)
    p.add_argument("--updates", type=int, default=2048)
    p.add_argument("--crop-l1-weight", type=float, default=0.0)
    p.add_argument("--rgb-delta-weight", type=float, default=0.0)
    p.add_argument("--spatial-luma-weight", type=float, default=0.0)
    p.add_argument("--rgb-delta-moving-extra", type=float, default=0.0)
    p.add_argument(
        "--hard-pixel-mode", choices=("rms", "top5", "mse", "cubic"), default="rms"
    )
    p.add_argument("--hard-pixel-mix", type=float, default=0.0)
    p.add_argument("--hard-pixel-scale", type=float, default=1.0)
    p.add_argument("--recent-stable-share", type=float, default=0.0)
    p.add_argument(
        "--region", choices=["box", "frame_change", "change_magnitude"], default="box"
    )
    a = p.parse_args()
    if not 0 <= a.recent_stable_share <= 1 or (
        a.recent_stable_share and (a.region != "frame_change" or not a.crop_l1_weight)
    ):
        p.error(
            "recent stable share requires frame-change weighting and a share in [0, 1]"
        )
    if (
        not 0 <= a.hard_pixel_mix <= 1
        or not math.isfinite(a.hard_pixel_scale)
        or a.hard_pixel_scale <= 0
    ):
        p.error("hard pixel mixing must be in [0, 1], with finite positive scale")
    if a.hard_pixel_mix and (a.region != "frame_change" or not a.crop_l1_weight):
        p.error("hard pixel ablation requires the frame-change-weighted baseline")
    if not math.isfinite(a.temporal_error_weight) or a.temporal_error_weight <= 0:
        p.error("temporal error weight must be finite and positive")
    if a.updates < 1 or not math.isfinite(a.crop_l1_weight) or a.crop_l1_weight < 0:
        p.error("updates must be positive and crop L1 weight finite and nonnegative")
    if not math.isfinite(a.rgb_delta_weight) or a.rgb_delta_weight < 0:
        p.error("RGB delta weight must be finite and nonnegative")
    if not math.isfinite(a.spatial_luma_weight) or a.spatial_luma_weight < 0:
        p.error("spatial luma weight must be finite and nonnegative")
    if not math.isfinite(a.rgb_delta_moving_extra) or a.rgb_delta_moving_extra < 0:
        p.error("extra weight on moving RGB differences must be finite and nonnegative")
    a.out.mkdir(exist_ok=True)
    torch.manual_seed(1408)
    torch.set_num_threads(1)
    torch.hub.set_dir(str(a.perceptual))
    clips = torch.load(a.blocks, weights_only=True, map_location="cpu", mmap=True)
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    assert len(items) == 72
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    net, _ = build("dit", "direct_velocity", gate_state=True)
    weights = torch.load(a.head, mmap=True, weights_only=True, map_location="cpu")
    trained_readout = "raw_condition_readout.readout" in weights["model"]
    if trained_readout and a.arm == "raw_endpoint":
        net.raw_condition_readout = RawConditionReadout()
    net.load_state_dict(weights["model"])
    del weights
    net = net.cuda().train()
    net.seed_velocity.requires_grad_(False)
    dc = DisplayCodec(a.decoder, "cuda")
    if a.arm == "native":
        net.native_history_detail = NativeHistoryDetail(dc.codec.basis).cuda()
    if a.arm == "raw_endpoint" and not trained_readout:
        net.raw_condition_readout = RawConditionReadout().cuda()
    params = [p for p in net.parameters() if p.requires_grad]
    for module in (dc.codec, dc.refine):
        module.eval().requires_grad_(False)
    lp = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=0.0002, fused=True)
    edge = static_edges(clips[0]["frames"][4:])
    assert int(edge.sum()) > 100
    # Shape checks use explicit frame, phase, and channel coordinates.
    marker = (
        torch.arange(2 * 2 * 4 * 1024, device="cuda").reshape(2, 2, 4, 1024).float()
    )
    assert torch.equal(planes(marker)[7, 123], marker[1, :, :, 3 * 256 + 123])
    assert torch.equal(grid(planes(marker)), marker)
    coarse = torch.arange(4 * 256, device="cuda")[None, :, None, None].float()
    out = net.expand_subcells(coarse, 2, 2)
    assert [out[0, 123, y, x].item() for y in range(2) for x in range(2)] == list(
        range(492, 496)
    )
    # Each batch item reads its own last history frame; compare prepared fine input exactly.
    hist = torch.randn(2, 4, 4, 1024, device="cuda")
    with torch.no_grad(), amp():
        multi = net.prepare(torch.zeros(2, 2048, device="cuda"), [hist])[2]
    assert torch.equal(
        multi.reshape(2, 4, 256, 4, 4),
        hist[..., -256:].permute(0, 3, 1, 2)[:, None].expand(-1, 4, -1, -1, -1),
    )
    cfg = dict(
        start=str(a.head),
        arm=a.arm,
        optimizer_steps=a.updates,
        blocks=72,
        seed_base=a.seed_base,
        source=clips[0]["spec"],
        trainable=sum(p.numel() for p in params),
        batch=1,
        lpips=0.05,
        temporal_error_weight=a.temporal_error_weight,
        crop_l1_weight=a.crop_l1_weight,
        rgb_delta_weight=a.rgb_delta_weight,
        rgb_delta_moving_extra=a.rgb_delta_moving_extra,
        region=a.region,
    )
    if a.hard_pixel_mix:
        cfg.update(
            hard_pixel_mode=a.hard_pixel_mode,
            hard_pixel_mix=a.hard_pixel_mix,
            hard_pixel_scale=a.hard_pixel_scale,
        )
    if a.recent_stable_share:
        quiet, area_ratio = recent_area_ratio(clips[0]["frames"], items)
        cfg.update(
            recent_stable_share=a.recent_stable_share, recent_area_ratio=area_ratio
        )
    if a.spatial_luma_weight:
        cfg["spatial_luma_weight"] = a.spatial_luma_weight
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    swanlab.init(
        project="wispell-video",
        name=f"{a.out.parent.name}-{a.out.name}",
        mode="online",
        on_online_error="raise",
        config=cfg,
    )
    rng = np.random.default_rng(41019)
    order = np.concatenate(
        [rng.permutation(72) for _ in range(math.ceil(a.updates / 72))]
    )
    region_totals = torch.zeros(3, device="cuda", dtype=torch.float64)
    for step in range(a.updates + 1):
        if step:
            i = int(order[step - 1])
            item = items[i]
            node = ((step - 1) // 72 + i) % 2
            eps = draw(item, a.seed_base + step)
            t = eps.new_tensor([node * 0.5])
            opt.zero_grad(set_to_none=True)
            lr = (
                0.0002
                * min(1, step / 32)
                * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.updates)))
            )
            opt.param_groups[0]["lr"] = lr
            with amp():
                cond = net.prepare(hidden[i], item[2])
            state = advance(net, cond, eps, 2, node)
            truth = item[3].float()
            # On the model's own half-step, these targets generally differ.
            target = (
                (truth - state) / (1 - node * 0.5)
                if a.arm in ("endpoint", "raw_endpoint")
                else truth - eps
            )
            with amp():
                v = net(cond, state, t, eps)
                rgb = dc.decode(state + (1 - node * 0.5) * v)
                gt = item[4].float() / 255
                weighted, shared_mse, variation_mse = temporal_velocity_mse(
                    v, target, a.temporal_error_weight
                )
                flow = (
                    F.mse_loss(v, target) if a.temporal_error_weight == 1 else weighted
                )
                if step == 1:
                    torch.testing.assert_close(
                        shared_mse + variation_mse,
                        F.mse_loss(v, target),
                        atol=1e-8,
                        rtol=1e-5,
                    )
                l1 = F.l1_loss(rgb, gt)
                perceptual_loss = 0.05 * lp(rgb, gt, normalize=True).mean()
                loss = flow + l1 + perceptual_loss
                if a.crop_l1_weight:
                    (ys, xs), _ = hand_region(clips[0], gt)
                    if a.region == "box":
                        local_l1 = F.l1_loss(rgb[:, :, ys, xs], gt[:, :, ys, xs])
                    else:
                        previous = clips[0]["frames"][4 * i + 3].to(gt.device)
                        active = changing_pixels(gt, previous)
                        pixel_weights = (
                            proportional_change_weights(gt, previous, active)
                            if a.region == "change_magnitude"
                            else active
                        )
                        if a.recent_stable_share:
                            pixel_weights = (
                                1 - a.recent_stable_share
                            ) * active + a.recent_stable_share * area_ratio * quiet[i]
                        error = (rgb.float() - gt).abs().mean(1)
                        # Match the extra per-pixel weight of the fixed-box arm.
                        local_l1 = (error * pixel_weights).sum() / error[
                            :, ys, xs
                        ].numel()
                        with torch.no_grad():
                            region_totals += torch.stack(
                                (
                                    l1.detach(),
                                    (error.detach() * active).mean(),
                                    a.crop_l1_weight * local_l1.detach(),
                                )
                            )
                    loss = loss + a.crop_l1_weight * local_l1
                    if a.hard_pixel_mix:
                        if a.hard_pixel_mode in ("mse", "cubic"):
                            harder = rgb_power_loss(rgb, gt, a.hard_pixel_mode)
                        else:
                            motion_weights = 1 + pixel_weights.float() * (
                                a.crop_l1_weight
                                * error.numel()
                                / error[:, ys, xs].numel()
                            )
                            harder = hard_pixel_loss(
                                error, motion_weights, a.hard_pixel_mode
                            )
                        base_pixel = l1 + a.crop_l1_weight * local_l1
                        loss = (
                            flow
                            + perceptual_loss
                            + (1 - a.hard_pixel_mix) * base_pixel
                            + a.hard_pixel_mix * a.hard_pixel_scale * harder
                        )
                if a.rgb_delta_weight:
                    delta_l1 = rgb_delta_l1(rgb, gt, a.rgb_delta_moving_extra)
                    loss = loss + a.rgb_delta_weight * delta_l1
                if a.spatial_luma_weight:
                    spatial = a.spatial_luma_weight * spatial_luma_gradient_l1(rgb, gt)
                    loss = loss + spatial
            loss.backward()
            if step in (1, 2, 101, a.updates):
                modules = dict(
                    patch=net.patch,
                    first=net.blocks[0].ffn,
                    last=net.blocks[-1].ffn,
                    readout=net.velocity_phase,
                    local=net.output,
                    frame_condition=net.frame_code,
                )
                grads = {
                    k: float(
                        sum(
                            p.grad.float().square().sum()
                            for p in mod.parameters()
                            if p.grad is not None
                        ).sqrt()
                    )
                    for k, mod in modules.items()
                }
                assert all(math.isfinite(v) and v > 0 for v in grads.values()), grads
                if net.raw_condition_readout is not None:
                    raw_grad = (
                        net.raw_condition_readout.readout.grad.float()
                        .flatten(2)
                        .norm(dim=(1, 2))
                    )
                    assert torch.isfinite(raw_grad).all() and (raw_grad > 0).all()
                print("gradients", step, grads, flush=True)
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            if step % 64 == 0:
                print("step", step, "loss", float(loss.detach()), flush=True)
                shares = {}
                if a.spatial_luma_weight:
                    shares["train/spatial_luma_l1"] = spatial.detach().item()
                    shares["train/spatial_luma_fraction"] = (
                        spatial.detach() / loss.detach()
                    ).item()
                if a.hard_pixel_mix:
                    shares["train/hard_pixel_calibrated"] = (
                        a.hard_pixel_scale * harder.detach()
                    ).item()
                if a.rgb_delta_weight:
                    shares["train/rgb_delta_l1"] = delta_l1.detach().item()
                if a.crop_l1_weight and a.region != "box":
                    total, active_l1, extra = region_totals.tolist()
                    shares.update(
                        {
                            "train/active_pixel_l1_fraction": active_l1
                            / max(total, 1e-12),
                            "train/active_weighted_pixel_l1_fraction": (
                                active_l1
                                * (
                                    1
                                    + a.crop_l1_weight
                                    * (1 - a.recent_stable_share)
                                    * error.numel()
                                    / error[:, ys, xs].numel()
                                )
                                if a.recent_stable_share
                                else active_l1 + extra
                            )
                            / max(total + extra, 1e-12),
                        }
                    )
                    if a.hard_pixel_mix:
                        for metric in (
                            "active_pixel_l1_fraction",
                            "active_weighted_pixel_l1_fraction",
                        ):
                            shares["train/baseline_" + metric] = shares.pop(
                                "train/" + metric
                            )
                    print("pixel_l1_shares", step, shares, flush=True)
                    region_totals.zero_()
                swanlab.log(
                    {
                        **shares,
                        "train/loss": float(loss.detach()),
                        "train/lr": lr,
                        "train/shared_velocity_mse": shared_mse.detach().item(),
                        "train/temporal_velocity_mse": variation_mse.detach().item(),
                    },
                    step=step,
                )
        if step in (0, 256, 512, 1024, 1536, a.updates):
            net.eval()
            scores = evaluate(
                net,
                hidden,
                items,
                clips[0],
                dc,
                edge,
                a.out,
                str(step),
                7050,
                step in (0, a.updates),
            )
            if a.paired_check and step == 0:
                reference = json.loads(a.paired_check.read_text())
                for key in (
                    "model_full",
                    "model_edge",
                    "model_hand",
                    "shuffled_condition_hand",
                ):
                    assert abs(scores[key] - reference[key]) < 0.00001, (
                        key,
                        scores[key],
                        reference[key],
                    )
                if net.raw_condition_readout is not None:
                    direct_ref = reference.get(
                        "shuffled_direct_only_hand", scores["model_hand"]
                    )
                    assert (
                        abs(scores["shuffled_direct_only_hand"] - direct_ref) < 0.00001
                    )
            swanlab.log(
                {
                    f"train_recon/{k}": v
                    for k, v in scores.items()
                    if isinstance(v, float)
                },
                step=step,
            )
            if step == a.updates:
                evaluate(
                    net,
                    hidden,
                    items,
                    clips[0],
                    dc,
                    edge,
                    a.out,
                    str(step),
                    107050,
                    diagnostics=bool(a.paired_check),
                )
                tmp = a.out / "head.tmp"
                torch.save(dict(model=net.state_dict(), step=step, config=cfg), tmp)
                tmp.replace(a.out / "head.pt")
            net.train()
    swanlab.finish()


if __name__ == "__main__":
    main()
