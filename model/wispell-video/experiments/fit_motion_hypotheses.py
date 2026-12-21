"""Compare regression and best-of-three texture training on the same fully supervised clips."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fit_full_frame_coverage import blocks, repeated_blocks, weight_map
from motion_hypotheses import blend, route_weights, target_route
from native_transport import NativeHead, project_rgb_delta, rgb
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


def outputs(net, dc, h, z, code, state, gt):
    # Ground truth enters after the trainable network has produced all textures and scores.
    earlier, coarse = rgb(dc, h), rgb(dc, z)
    base, candidates, logits = net(
        earlier,
        coarse,
        code,
        code.new_zeros(len(code), 2),
        state,
        return_hypotheses=True,
    )

    def decode(delta):
        return dc.decode(project_rgb_delta(dc, z, delta)).reshape_as(coarse)

    with torch.no_grad():
        decoded = torch.stack(
            [decode(base + candidate) for candidate in candidates.unbind(1)], 1
        )
        oracle = target_route(decoded, gt)
    return base, candidates, logits, oracle, decode, decoded


def main():
    import swanlab
    from lpips import LPIPS

    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "cache",
        "base",
        "state",
        "checkpoint",
        "perceptual_cache",
        "out",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("mode", choices=("hypothesis_soft", "hypothesis_choice"))
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(931)
    torch.hub.set_dir(str(a.perceptual_cache))
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    data = blocks(a.root, a.cache, dc, load_head(a.base))
    state = torch.load(a.state, map_location="cuda", weights_only=True)
    net = NativeHead(a.mode).cuda()
    weights = torch.load(a.checkpoint, map_location="cuda", weights_only=True)
    if a.probe:
        net.load_state_dict(weights)
        probe(a, net.eval(), dc, data, state)
        return
    missing, unexpected = net.load_state_dict(weights, strict=False)
    if unexpected or set(missing) != {
        k for k in net.state_dict() if k.startswith("hypotheses.")
    }:
        raise ValueError("parent checkpoint must supply every inherited parameter")
    metric = (
        LPIPS(net="squeeze", version="0.1", spatial=True, verbose=False)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, fused=True)
    swanlab.init(
        project="wispell-video",
        name=f"full-frame-{a.mode}-51",
        mode="online",
        on_online_error="raise",
        config=dict(
            steps=a.steps,
            blocks=len(data),
            params=sum(x.numel() for x in net.parameters()),
            batch=2,
            hypotheses=3,
            lpips=0.05,
            choice_ce=0.005,
        ),
    )
    samples = repeated_blocks(data)
    for step in range(1, a.steps + 1):
        lr = (
            0.0003
            * min(1, step / 60)
            * (0.12 + 0.44 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device="cuda")
        for _ in range(2):
            code, h, z, target, origin = next(samples)
            code, h, z = [v.cuda().clone() for v in (code, h, z)]
            gt = target.cuda().float()[None] / 255
            mask = weight_map(gt, origin, "full")
            with torch.autocast("cuda", torch.bfloat16):
                base, offsets, logits, oracle, decode, _ = outputs(
                    net, dc, h, z, code, state, gt
                )
                allocation = (
                    oracle if net.hard_hypothesis else route_weights(logits, False)
                )
                pred = decode(base + blend(offsets, allocation))
            fidelity = (pred - gt).abs().mean((1, 2))
            perceptual = metric(pred[0], gt[0], normalize=True).mean(0)
            cell_weight = F.avg_pool2d(mask, 16, stride=16) * 256
            ce = (
                -(oracle * logits.log_softmax(1)).sum(1, keepdim=True) * cell_weight
            ).sum()
            loss = ((fidelity + 0.05 * perceptual) * mask[0]).sum() + 0.005 * ce
            (loss / 2).backward()
            selected = logits.detach().argmax(1, keepdim=True)
            agree = (oracle.gather(1, selected) * cell_weight).sum()
            totals += torch.stack((loss.detach(), ce.detach(), agree)) / 2
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 32 == 0:
            loss_value, ce_value, acc = totals.tolist()
            metrics = {
                "train/loss": loss_value,
                "train/router_ce": ce_value,
                "train/router_agreement": acc,
                "train/lr": lr,
            }
            swanlab.log(metrics, step=step)
            print(step, json.dumps(metrics), flush=True)
        if step in (128, 512, a.steps):
            path = a.out / f"{a.mode}-{step}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(net.state_dict(), tmp)
            tmp.replace(path)
    swanlab.finish()


@torch.inference_mode()
def probe(a, net, dc, data, state):
    # All 51 blocks are trained. Use the original hand ROI and float movement mask
    # from score_native_transport and verify the factual reconstruction separately.
    from score_native_transport import predict

    groups = {}
    gate_mass = {key: np.zeros(3) for key in ("soft", "hard", "oracle")}
    for i in range(3):
        clip_images = {"original": [], "oracle": [], "factual": []}
        spec = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        x, y, r, b = [
            round(q * n) for q, n in zip(spec["relative_box"], (1024, 576, 1024, 576))
        ]
        for code, h, z, target, _ in data[17 * i : 17 * (i + 1)]:
            code, h, z = [v.cuda() for v in (code, h, z)]
            gt = target.cuda().float()[None] / 255
            with torch.autocast("cuda", torch.bfloat16):
                base, offsets, logits, oracle, decode, all_rgb = outputs(
                    net, dc, h, z, code, state, gt
                )
                soft = route_weights(logits, False)
                hard = route_weights(logits, True)
                pics = {
                    k: decode(base + blend(offsets, w))
                    for k, w in [("soft", soft), ("hard", hard), ("oracle", oracle)]
                }
                pics.update(
                    {f"candidate{j}": im for j, im in enumerate(all_rgb.unbind(1))}
                )
                zcheck = predict(
                    net,
                    dc,
                    h.reshape(-1, 2304, 1024).transpose(0, 1),
                    z.reshape(-1, 2304, 1024).transpose(0, 1),
                    code,
                    state,
                )
                actual = dc.decode(zcheck.transpose(0, 1).reshape_as(z)).reshape_as(gt)
                if not torch.allclose(
                    actual,
                    pics["hard" if net.hard_hypothesis else "soft"],
                    rtol=0,
                    atol=1e-5,
                ):
                    raise ValueError("probe does not reproduce normal inference")
            motion = gt.mean(2).diff(dim=1)[0, :, y:b, x:r].abs() >= 5 / 255
            for name, weight in (("soft", soft), ("hard", hard), ("oracle", oracle)):
                weight = F.interpolate(
                    weight, size=gt.shape[-2:], mode="bilinear", align_corners=False
                )
                gate_mass[name] += (
                    (weight[0, :, y:b, x:r] * motion.sum(0)[None])
                    .sum((1, 2))
                    .cpu()
                    .numpy()
                )
            for name, im in (
                ("original", gt),
                ("oracle", pics["oracle"]),
                ("factual", actual),
            ):
                clip_images[name].append(
                    im[0, :, :, y:b, x:r]
                    .permute(0, 2, 3, 1)
                    .mul(255)
                    .round()
                    .byte()
                    .cpu()
                    .numpy()
                )
            for k, im in pics.items():
                error = (im - gt).square().mean(2)[0, 1:, y:b, x:r]
                change = im.diff(dim=1)[0, :, :, y:b, x:r].permute(0, 2, 3, 1)[motion]
                real = gt.diff(dim=1)[0, :, :, y:b, x:r].permute(0, 2, 3, 1)[motion]
                vals = [
                    motion.sum().item(),
                    error[motion].double().sum().item(),
                    change.square().double().sum().item(),
                    (change * real).double().sum().item(),
                    real.square().double().sum().item(),
                ]
                groups.setdefault(k, np.zeros(5))[:] += vals
        np.savez_compressed(
            a.out / f"clip-{i}.npz",
            **{k: np.concatenate(v) for k, v in clip_images.items()},
        )
    result = {}
    for k, (n, err, power, dot, truth) in groups.items():
        if n != 536220:
            raise ValueError("incorrect motion mask")
        result[k] = dict(
            pixels=int(n),
            hand_db=-10 * math.log10(err / n),
            change_ratio=math.sqrt(power / truth),
            cosine=dot / math.sqrt(truth * power),
        )
    (a.out / "hypothesis-probe.json").write_text(json.dumps(result, indent=2))
    if any(abs(v.sum() - 536220) > 2 for v in gate_mass.values()):
        raise ValueError("gate mass does not match moving pixel support")
    (a.out / "route-fractions.json").write_text(
        json.dumps({k: (v / v.sum()).tolist() for k, v in gate_mass.items()})
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
