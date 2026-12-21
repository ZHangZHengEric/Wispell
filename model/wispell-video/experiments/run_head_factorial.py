"""Train and score a paired 2x2 visual-head ablation on the three fixed training clips."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build, count
from score_sharp_packet import DisplayCodec


def amp():
    return torch.autocast("cuda", torch.bfloat16)


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def one_trunk(trunk, item):
    with torch.no_grad(), amp():
        hidden, _ = trunk.backbone(item[0], item[1])
    assert hidden.shape == (1, 1, 2048)
    return hidden[:, 0]


def sample(net, trunk, dc, item, eps, steps=2):
    if steps < 1:
        raise ValueError("sampling requires at least one Euler step")
    with amp():
        cond = net.prepare(one_trunk(trunk, item), item[2])
        state = eps
        for i in range(steps):
            state = state + (1 / steps) * net(
                cond, state, eps.new_tensor([i / steps]), eps
            )
        return dc.decode(state)


def save(net, opt, step, args):
    dest = args.out / f"checkpoint-{step}.pt"
    tmp = dest.with_suffix(".tmp")
    # Each completed snapshot can resume at the exact same sample and noise schedule.
    torch.save(
        dict(
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            step=step,
            arm=args.arm,
            readout=args.readout,
        ),
        tmp,
    )
    tmp.replace(dest)


def schedule():
    rng = np.random.default_rng(2309)
    return np.concatenate([rng.permutation(51) for _ in range(41)])[:2048].reshape(
        1024, 2
    )


def train(net, trunk, dc, items, args, ffn):
    import swanlab
    from lpips import LPIPS

    auxiliary = args.arm in ("B", "D")
    perceptual = (
        LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
        if auxiliary
        else None
    )
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad), lr=2e-4, fused=True
    )
    order = schedule()
    completed = 0
    snapshots = sorted(
        args.out.glob("checkpoint-*.pt"), key=lambda p: int(p.stem.split("-")[-1])
    )
    if snapshots:
        data = torch.load(
            snapshots[-1], map_location="cpu", weights_only=True, mmap=True
        )
        assert data["arm"] == args.arm
        assert data.get("readout", "bilinear") == args.readout
        net.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        completed = data["step"]
        del data
    if completed == 1024:
        return
    swanlab.init(
        project="wispell-video",
        name=f"51-block-{args.out.parent.name}-{args.arm}",
        mode="online",
        on_online_error="raise",
        config=dict(
            arm=args.arm,
            readout=args.readout,
            head_parameters=count(net),
            dit_ffn=ffn if args.arm in "CD" else 0,
            optimizer_steps=1024,
            seed=1408,
            effective_batch=2,
            sample_order=hashlib.sha256(order.tobytes()).hexdigest(),
            condition_width=2048,
            frozen_trunk_step=2352,
            recon=True,
            history="all earlier in excerpt; latest full, older 6x8",
            pixel_l1=int(auxiliary),
            lpips=0.05 if auxiliary else 0,
            flow_mse=1,
        ),
    )
    start = time.perf_counter()
    for i in range(completed, 1024):
        opt.zero_grad(set_to_none=True)
        step = i + 1
        lr = (
            2e-4
            * min(step / 64, 1)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / 1024)))
        )
        opt.param_groups[0]["lr"] = lr
        values = torch.zeros(3, device="cuda")
        for j, index in enumerate(order[i]):
            item = items[index]
            rng = generator(1408000 + i * 2 + j)
            t = ((torch.rand(1, generator=rng, device="cuda") - 0.25) / 0.75).clamp_min(
                0
            )
            truth = item[3].float()
            eps = torch.randn(truth.shape, device="cuda", generator=rng) * 0.5
            z = torch.lerp(eps, truth, t[:, None, None, None])
            with amp():
                cond = net.prepare(one_trunk(trunk, item), item[2])
                v = net(cond, z, t, eps)
                fm = (v - (truth - eps)).square().mean()
                objective = fm
                if auxiliary:
                    pixels = dc.decode(z + (1 - t[:, None, None, None]) * v)
                    target = item[4].float() / 255
                    l1 = F.l1_loss(pixels, target)
                    lp = perceptual(pixels, target, normalize=True).mean()
                    objective = objective + l1 + 0.05 * lp
                    values[1:] += torch.stack((l1.detach(), lp.detach())) / 2
            (objective / 2).backward()
            values[0] += fm.detach() / 2
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 32 == 0:
            tval = values.tolist()
            metrics = (
                dict(zip(("train/velocity_mse", "train/pixel_l1", "train/lpips"), tval))
                if auxiliary
                else {"train/velocity_mse": tval[0]}
            )
            metrics.update(
                {
                    "train/lr": lr,
                    "train/gradient_norm": float(norm),
                    "train/epoch": 2 * step / 51,
                }
            )
            print(step, round(time.perf_counter() - start, 2), metrics, flush=True)
            swanlab.log(metrics, step=step)
        if step in (128, 512, 1024):
            save(net, opt, step, args)
    swanlab.finish()


@torch.inference_mode()
def evaluate(net, trunk, dc, items, clips, args):
    n = 0
    sse = codec_sse = ghost = previous_energy = 0.0
    ghost_n = 0
    for i, clip in enumerate(clips):
        x, y, r, b = [
            round(v * k)
            for v, k in zip(clip["spec"]["relative_box"], (1024, 576, 1024, 576))
        ]
        frames, codecs = [], []
        target = clip["frames"][:, :, y:b, x:r].cuda().float() / 255
        for j in range(17):
            index = 17 * i + j
            item = items[index]
            eps = (
                torch.randn(
                    item[3].shape, generator=generator(7050 + index), device="cuda"
                )
                * 0.5
            )
            out = sample(net, trunk, dc, item, eps)[:, :, y:b, x:r]
            ref = dc.decode(item[3])[:, :, y:b, x:r]
            gt = target[4 * j + 4 : 4 * j + 8]
            mask = gt.mean(1).diff(dim=0).abs() >= 5 / 255
            n += int(mask.sum())
            sse += (out - gt).square().mean(1)[1:][mask].double().sum().item()
            codec_sse += (ref - gt).square().mean(1)[1:][mask].double().sum().item()
            # A disocclusion proxy: a changed pixel returns to an older color, departing
            # from the previous block's last frame. Signed carryover 1 = old color retained.
            if j >= 1:
                prev = target[4 * j + 3]
                older = target[: 4 * j]
                olddiff = prev - gt
                returned = (gt[:, None] - older[None]).abs().mean(2).amin(1) <= 6 / 255
                active = returned & (olddiff.abs().mean(1) >= 20 / 255)
                ghost += ((out - gt) * olddiff).mean(1)[active].double().sum().item()
                previous_energy += (
                    olddiff.square().mean(1)[active].double().sum().item()
                )
                ghost_n += int(active.sum())
            for dest, val in ((frames, out), (codecs, ref)):
                dest.append(
                    (val * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                )
        np.savez_compressed(
            args.out / f"clip-{i}.npz",
            frames=np.concatenate(frames),
            codec=np.concatenate(codecs),
            original=clip["frames"][4:, :, y:b, x:r].permute(0, 2, 3, 1).numpy(),
        )
    assert n == 536220 and ghost_n > 0
    metrics = dict(
        hand_db=10 * math.log10(n / sse),
        codec_db=10 * math.log10(n / codec_sse),
        pixels=n,
        parameters=count(net),
        carryover=ghost / previous_energy,
        carryover_pixels=ghost_n,
        updates=1024,
        seed=7050,
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)


@torch.inference_mode()
def benchmark(net, trunk, dc, items, steps=2):
    durations = []
    for i in range(60):
        index = (i * 19) % 51
        item = items[index]
        eps = (
            torch.randn(item[3].shape, generator=generator(7050 + index), device="cuda")
            * 0.5
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        sample(net, trunk, dc, item, eps, steps)
        torch.cuda.synchronize()
        if i >= 9:
            durations.append(1000 * (time.perf_counter() - start))
    return dict(
        median_ms=float(np.median(durations)),
        p90_ms=float(np.quantile(durations, 0.9)),
        n=len(durations),
        gpu=torch.cuda.get_device_name(0),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("blocks", "trunk", "decoder", "perceptual_cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("arm", choices=list("ABCD"))
    p.add_argument("--bench", action="store_true")
    p.add_argument(
        "--readout",
        choices=("bilinear", "subpixel", "direct_velocity"),
        default="bilinear",
    )
    args = p.parse_args()
    torch.manual_seed(1408)
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True)
    torch.hub.set_dir(str(args.perceptual_cache))
    trunk, prefix = FrozenTrunk.load(args.trunk)
    clips = torch.load(args.blocks, map_location="cpu", weights_only=True, mmap=True)
    items = live_inputs(clips, trunk, prefix)
    dc = DisplayCodec(args.decoder, "cuda")
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    net, ffn = build("cnn" if args.arm in "AB" else "dit", args.readout)
    net = net.cuda()
    print("parameters", count(net), "ffn", ffn, flush=True)
    if not args.bench:
        train(net, trunk, dc, items, args, ffn)
        evaluate(net.eval(), trunk, dc, items, clips, args)
    else:
        snap = torch.load(
            args.out / "checkpoint-1024.pt",
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        assert (
            snap["arm"] == args.arm and snap.get("readout", "bilinear") == args.readout
        )
        net.load_state_dict(snap["model"])
        timing = benchmark(net.eval(), trunk, dc, items)
        (args.out / "timing.json").write_text(json.dumps(timing, indent=2))
        print(timing, flush=True)


if __name__ == "__main__":
    main()
