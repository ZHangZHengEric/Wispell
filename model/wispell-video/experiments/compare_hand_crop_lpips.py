"""Compare full-frame supervision with the same loss plus a fixed hand-window LPIPS."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import swanlab
import torch
from lpips import LPIPS
from torch.nn import functional as F

from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw, evaluate
from check_calibrated_state import load_field
from head_factorial_data import FrozenTrunk, live_inputs
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec


def paired_schedule():
    rng = np.random.default_rng(41019)
    return [
        (int(i), (int(i) + epoch) % 2, 6200000 + epoch * 51 + k)
        for epoch in range(20)
        for k, i in enumerate(rng.permutation(51))
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blocks", "trunk", "decoder", "cache", "checkpoint", "adapters", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("arm", choices=("full", "crop"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1408)
    torch.set_num_threads(1)
    torch.hub.set_dir(str(args.cache))
    clips = torch.load(args.blocks, mmap=True, weights_only=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    net = load_field(args.checkpoint, "gate", args.adapters)
    net.requires_grad_(True)
    net.memory.query.requires_grad_(False)
    net.memory.output.requires_grad_(False)
    net.seed_velocity.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    dc = DisplayCodec(args.decoder, "cuda")
    for model in (dc.codec, dc.refine):
        model.eval().requires_grad_(False)
    percept = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    schedule = paired_schedule()
    extra = 0.05 if args.arm == "crop" else 0.0
    cfg = dict(
        start=str(args.adapters / "gate-adapter.pt"),
        parameters=sum(p.numel() for p in params),
        blocks=len(items),
        updates=len(schedule),
        schedule_sha256=hashlib.sha256(
            np.array(schedule, dtype="<i8").tobytes()
        ).hexdigest(),
        flow_mse=1,
        pixel_l1=1,
        full_lpips=0.05,
        crop_lpips=extra,
        steps=2,
        lr_peak=0.0002,
        warmup=32,
        eval_seeds=[7050, 107050],
    )
    assert len(schedule) == 1020 and len(items) == 51
    print("paired configuration", cfg, flush=True)
    swanlab.init(
        project="wispell-video",
        name=f"{args.out.parent.name}-{args.arm}",
        mode="online",
        on_online_error="raise",
        config=cfg,
    )
    with torch.no_grad(), amp():
        initial_conditions = [net.prepare(h, item[2]) for h, item in zip(hidden, items)]
    initial = evaluate(
        net, items, initial_conditions, clips, dc, percept, "initial", args.out, (2,)
    )
    ref = json.loads((args.adapters / "gate.json").read_text())
    for key, row in initial.items():
        assert all(abs(row[m] - ref[key][m]) < 0.001 for m in ("full_db", "hand_db"))
    del initial_conditions

    opt = torch.optim.AdamW(params, lr=cfg["lr_peak"], fused=True)
    acc = torch.zeros(5, device="cuda")
    for step, (i, node, seed) in enumerate(schedule, 1):
        item = items[i]
        gt = item[4].float() / 255
        eps = draw(item, seed)
        t = eps.new_tensor([node / 2])
        opt.zero_grad(set_to_none=True)
        lr = (
            cfg["lr_peak"]
            * min(1, step / cfg["warmup"])
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / len(schedule))))
        )
        opt.param_groups[0]["lr"] = lr
        with amp():
            cond = net.prepare(hidden[i], item[2])
        state = advance(net, cond, eps, 2, node)
        with amp():
            v = net(cond, state, t, eps)
            flow = (v - (item[3].float() - eps)).square().mean()
            rgb = dc.decode(state + (1 - t[:, None, None, None]) * v)
            l1 = F.l1_loss(rgb, gt)
            lp = percept(rgb, gt, normalize=True).mean()
            (ys, xs), _ = hand_region(clips[i // 17], gt)
            with torch.set_grad_enabled(bool(extra)):
                crop = percept(
                    rgb[:, :, ys, xs], gt[:, :, ys, xs], normalize=True
                ).mean()
            loss = flow + l1 + 0.05 * lp
            if extra:
                loss = loss + extra * crop
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        acc += torch.stack((flow, l1, lp, crop, loss)).detach()
        if step % 51 == 0:
            row = dict(
                zip(
                    ("flow", "pixel_l1", "full_lpips", "hand_lpips", "loss"),
                    (acc / 51).tolist(),
                )
            )
            print("optimizer step", step, row, flush=True)
            swanlab.log(
                {**{f"train/{k}": v for k, v in row.items()}, "train/lr": lr}, step=step
            )
            acc.zero_()
    snap = args.out / "head.pt"
    tmp = snap.with_suffix(".tmp")
    torch.save(dict(model=net.state_dict(), config=cfg, step=len(schedule)), tmp)
    tmp.replace(snap)
    with torch.no_grad(), amp():
        final_conditions = [net.prepare(h, item[2]) for h, item in zip(hidden, items)]
    metrics = evaluate(
        net, items, final_conditions, clips, dc, percept, args.arm, args.out, (2,)
    )
    swanlab.log(
        {f"eval/{k}": v for k, v in metrics["7050-2"].items() if isinstance(v, float)},
        step=len(schedule),
    )
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    swanlab.finish()


if __name__ == "__main__":
    main()
