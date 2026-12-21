"""Paired long-run picture-loss comparison on the frozen-codec 12-second task."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import swanlab
import torch
from lpips import LPIPS

from audit_hard_pixels import load_head
from fit_dit_clip import (
    DisplayCodec,
    FrozenTrunk,
    advance,
    amp,
    changing_pixels,
    draw,
    evaluate,
    hand_region,
    hard_pixel_loss,
    live_inputs,
    one_trunk,
    rgb_delta_l1,
    static_edges,
    temporal_velocity_mse,
)
from wispell_video.picture_loss import block_picture_loss


def reference_picture(rgb, gt, prev, clip, lp):
    err = (rgb.float() - gt).abs().mean(1)
    active = changing_pixels(gt, prev)
    (ys, xs), _ = hand_region(clip, gt)
    extra = err.numel() / err[:, ys, xs].numel()
    w = 1 + extra * active
    pix = 0.5 * (err * w).mean() + 0.5 * 0.4711457072752806 * hard_pixel_loss(
        err, w, "rms"
    )
    return (
        pix
        + rgb_delta_l1(rgb, gt, 28.444444444444443)
        + 0.05 * lp(rgb, gt, normalize=True).mean()
    )


def fit(a):
    torch.set_num_threads(1)
    torch.manual_seed(1408)
    a.out.mkdir(exist_ok=True)
    torch.hub.set_dir(str(a.perceptual))
    clips = torch.load(a.clip, mmap=True, map_location="cpu", weights_only=True)
    clip = clips[0]
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, x) for x in items]
    del trunk
    n = len(items)
    assert n == 72
    tail = a.objective == "tail"
    net = load_head(a.head).train()
    net.seed_velocity.requires_grad_(False)
    dc = DisplayCodec(a.decoder, "cuda")
    for m in (dc.codec, dc.refine):
        m.eval().requires_grad_(False)
    lp = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, fused=True)
    edge = static_edges(clip["frames"][4:])

    def predict(i, node, seed):
        x = items[i]
        eps = draw(x, seed)
        with amp():
            cond = net.prepare(hidden[i], x[2])
            if a.rollout:
                mid = eps + 0.5 * net(cond, eps, eps.new_zeros(1), eps)
                final = mid + 0.5 * net(cond, mid, eps.new_full((1,), 0.5), eps)
                return dc.decode(final), None, None
        state = advance(net, cond, eps, 2, node)
        remaining = 1 - 0.5 * node
        with amp():
            v = net(cond, state, eps.new_tensor([1 - remaining]), eps)
            rgb = dc.decode(state + remaining * v)
        return rgb, v, (x[3].float() - state) / remaining

    def gt(i):
        return items[i][4].float() / 255

    @torch.no_grad()
    def calibrate():
        base = unified = 0.0
        for node in (0, 1):
            residuals = []
            for i in range(n):
                rgb, _, _ = predict(i, node, 13200000 + 2 * i + node)
                with amp():
                    base += reference_picture(
                        rgb, gt(i), clip["frames"][4 * i + 3].cuda(), clip, lp
                    ).item()
                residuals.append((rgb.float() - gt(i)).cpu())
            for i, e in enumerate(residuals):
                before = residuals[i - 1][-1:].cuda() if i else None
                after = residuals[i + 1][:1].cuda() if i + 1 < n else None
                unified += block_picture_loss(
                    e.cuda(), before, after, n, tail=tail
                ).item()
        return base / unified

    scale = calibrate()
    cfg = dict(
        start=str(a.head),
        objective=a.objective,
        updates=a.steps,
        peak_lr=a.lr,
        scale=scale,
        seed=a.seed,
        blocks=n,
        source=clip["spec"],
        flow_weight=0.0 if a.rollout else 1.0,
        temporal_velocity_weight=4.0,
        optimizer="AdamW",
        warmup=32,
        decode_steps=2,
    )
    if a.rollout:
        cfg["picture_on_full_differentiable_rollout"] = True
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    swanlab.init(
        project="wispell-video",
        name=f"{a.out.parent.name}-{a.out.name}",
        mode="online",
        on_online_error="raise",
        config=cfg,
    )
    rng = np.random.default_rng(41019)
    order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(a.steps / n))])
    first = 0
    if a.resume:
        ck = torch.load(
            a.out / "last.pt", weights_only=True, map_location="cpu", mmap=True
        )
        if ck["config"] != cfg:
            raise ValueError("resume configuration differs")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first = ck["step"]
        del ck
    for step in range(first, a.steps + 1):
        if step > first:
            i = int(order[step - 1])
            node = ((step - 1) // n + i) % 2
            seed = a.seed + step
            before = after = None
            if a.objective != "reference":
                with torch.no_grad():
                    if i:
                        before = (
                            predict(i - 1, node, seed + 10000000)[0][-1:].float()
                            - gt(i - 1)[-1:]
                        )
                    if i + 1 < n:
                        after = (
                            predict(i + 1, node, seed + 20000000)[0][:1].float()
                            - gt(i + 1)[:1]
                        )
            rgb, v, target = predict(i, node, seed)
            with amp():
                flow = (
                    rgb.new_zeros(())
                    if a.rollout
                    else temporal_velocity_mse(v, target, 4)[0]
                )
                if a.objective == "reference":
                    picture = reference_picture(
                        rgb, gt(i), clip["frames"][4 * i + 3].cuda(), clip, lp
                    )
                else:
                    picture = scale * block_picture_loss(
                        rgb.float() - gt(i), before, after, n, tail=tail
                    )
                total = flow + picture
            opt.zero_grad(set_to_none=True)
            lr = (
                a.lr
                * min(1, step / 32)
                * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
            )
            opt.param_groups[0]["lr"] = lr
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            if step % 64 == 0:
                print(
                    "step",
                    step,
                    "picture",
                    float(picture.detach()),
                    "flow",
                    float(flow.detach()),
                    flush=True,
                )
                swanlab.log(
                    dict(
                        loss=float(total.detach()),
                        picture=float(picture.detach()),
                        flow=float(flow.detach()),
                        lr=lr,
                    ),
                    step=step,
                )
        if step in (0, 256, 512, 1024, a.steps) or step % 2048 == 0:
            net.eval()
            scores = evaluate(
                net,
                hidden,
                items,
                clip,
                dc,
                edge,
                a.out,
                str(step),
                7050,
                step in (0, a.steps),
            )
            if step == 0:
                ref = json.loads(a.paired.read_text())
                for key in ("model_full", "model_hand", "model_edge"):
                    assert abs(ref[key] - scores[key]) < 1e-5
            swanlab.log(
                {"recon/" + k: v for k, v in scores.items() if isinstance(v, float)},
                step=step,
            )
            if step:
                temp = a.out / "last.tmp"
                torch.save(
                    dict(
                        model=net.state_dict(),
                        optimizer=opt.state_dict(),
                        step=step,
                        config=cfg,
                    ),
                    temp,
                )
                temp.replace(a.out / "last.pt")
            if step == a.steps:
                evaluate(
                    net, hidden, items, clip, dc, edge, a.out, str(step), 107050, True
                )
                torch.save(
                    dict(model=net.state_dict(), step=step, config=cfg),
                    a.out / "head.tmp",
                )
                (a.out / "head.tmp").replace(a.out / "head.pt")
            net.train()
    swanlab.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clip", "trunk", "decoder", "perceptual", "head", "paired", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("objective", choices=("reference", "unified", "tail"))
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--seed", type=int, default=13100000)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--rollout",
        action="store_true",
        help="Train the actual two-step reconstruction using the picture objective alone.",
    )
    fit(p.parse_args())
