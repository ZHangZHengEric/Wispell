"""Full-manifest, observed-position Omni V2 reconstruction. No LM or future targets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F

import train_mixed_reconstruction as data
from wispell_video.omni_v2 import OmniV2


KINDS = ("image", "silent", "av", "music")
NAMES = ("flow", "picture", "audio", "visual_codec", "audio_codec")


class Scores:
    def __init__(self, device):
        # MSE sum, count and reference energy. No averaging of logarithms.
        self.values = torch.zeros(4, 4, 3, device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, kind, pred, target, direct=False, valid=None):
        audio = valid is not None
        if audio:
            pred, target = pred[valid], target[valid]
        else:
            pred = pred.clamp(0, 1)
        idx = int(audio) * 2 + int(direct)
        row = self.values[KINDS.index(kind), idx]
        row[0] += (pred.float() - target).square().sum()
        row[1] += target.numel()
        row[2] += target.float().square().sum() if audio else target.numel()

    def finish(self, prefix, sync=False):
        a = data.reduce_sum(self.values) if sync else self.values
        out = {}
        for kind, rows in zip(KINDS, a.tolist()):
            for label, (err, n, signal) in zip(
                ("dit_psnr", "codec_psnr", "snr", "codec_snr"), rows
            ):
                if n:
                    out[f"{prefix}/{kind}/{label}"] = 10 * math.log10(
                        max(signal, 1e-15) / max(err, 1e-15)
                    )
        return out


def objective(net, lp, pack, idx, a, world, device, *, evaluate=False):
    items, counts, cpu = pack
    spans = data.stage_inputs(cpu, device)
    chosen, sc = data.direct_spans(
        items, data.shared_codec_positions(idx * a.length, a.length, a.seed)
    )
    counts = counts + [sum(sc[:3]), sc[4]]
    if not evaluate and world > 1:
        counts = data.reduce_sum(torch.tensor(counts, device=device)).tolist()
    nvis = max(sum(counts[:2]), 1)
    totals = torch.zeros(len(NAMES), device=device)
    zero_count = totals.new_zeros(())
    scores = Scores(device)
    # Raw history is replayed through the live encoder. Do not keep stale
    # detached memory or retain every DiT backward graph across spans.
    history = {}
    seen = 0
    gen = torch.Generator(device=device).manual_seed(a.seed + idx)
    for item, (x, refs, wav, valid), take in zip(items, spans, chosen, strict=True):
        kind, row, start, n, _, mask = item
        key = (id(row), start)
        past = history.pop(key, []) if kind != "image" else []
        pixels = None
        if x is not None:
            frames = x[:, None] if kind == "image" else x[1:]
            pixels = frames.movedim(-1, 2).float() / 255.0
        sound = mask is not None and bool(mask.any())
        if not sound:
            wav = valid = None
        terms = [totals.new_zeros(()) for _ in NAMES]
        with torch.autocast("cuda", torch.bfloat16):
            code, z, az = net.encode(pixels, wav, valid)
            if z is not None:
                refs_z = [
                    net.visual.encode(r[:, None].movedim(-1, 2).float() / 255.0).float()
                    / net.config.scale
                    for r in refs
                ]
                for prior, _, _ in past:
                    refs_z.append(net.visual.encode(prior).float() / net.config.scale)
                if evaluate:
                    noise = torch.randn(z.shape, generator=gen, device=device)
                    _, pred = net.sample(
                        code,
                        pixels.shape[-2:],
                        z.size(1),
                        a.eval_steps,
                        refs_z,
                        noise=noise,
                        targets=z,
                    )
                else:
                    t = net.sample_time(z, a.one_jump)
                    zero_count += (t == 0).sum()
                    fm, estimate = net.flow(code, z, refs_z, t=t, one_jump=a.one_jump)
                    terms[0] = fm * n / nvis
                    pred = net.decode(estimate, pixels.shape[-2:])
                selection = list(range(n)) if evaluate else list(take)
                if selection:
                    direct = net.decode(z[selection], pixels.shape[-2:])
            if az is not None:
                old = [(w, m) for _, w, m in past if w is not None]
                oldz = (
                    net.audio.encode(
                        torch.cat([w.masked_fill(~m, 0).reshape(-1) for w, m in old])
                    )
                    if old
                    else None
                )
                slots = (
                    torch.cat([m.reshape(-1) for _, m in old] + [valid.reshape(-1)])
                    .reshape(-1, 32, 125)
                    .any(-1)
                )
                out = net.sound(code, az, oldz, slots[:-1])
                audio = net.audio.decode(out).reshape_as(wav).float()
                audio_ix = list(range(n)) if evaluate else list(take)
                if audio_ix:
                    ad = net.audio.decode(az[audio_ix]).float()
        if kind != "image":
            history[id(row), start + n] = past + [(pixels, wav, valid)]
        if z is not None:
            if not evaluate:
                y, gt = pred.flatten(0, 1).float(), pixels.flatten(0, 1)
                terms[1] = (
                    (
                        data.image_picture_objective(y, gt, lp)[0]
                        if kind == "image"
                        else data.video_picture(y, gt, lp)
                    )
                    * n
                    / nvis
                )
                if selection:
                    terms[3] = (
                        F.mse_loss(direct.float(), pixels[selection])
                        * len(selection)
                        / max(counts[8], 1)
                    )
            labels = (
                ["image"]
                if kind == "image"
                else [
                    "av" if b else "silent"
                    for b in (
                        mask.reshape(n, -1).any(1).tolist()
                        if mask is not None
                        else [False] * n
                    )
                ]
            )
            for label in set(labels):
                ix = [i for i, k in enumerate(labels) if k == label]
                scores.add(label, pred[ix], pixels[ix])
                jj = [j for j, i in enumerate(selection) if labels[i] == label]
                if jj:
                    scores.add(
                        label, direct[jj], pixels[[selection[j] for j in jj]], True
                    )
        if az is not None:
            name = "av" if kind == "video" else "music"
            scores.add(name, audio, wav, valid=valid)
            if not evaluate:
                terms[2] = data.audio_terms(audio, wav, valid, counts)
            if audio_ix:
                target = wav.reshape(n, -1)[audio_ix]
                keep = valid.reshape(n, -1)[audio_ix]
                scores.add(name, ad, target, True, keep)
                terms[4] = (ad - target).abs().masked_select(keep).sum() / max(
                    counts[9], 1
                )
        if not evaluate:
            values = torch.stack(terms)
            (values.sum() * world).backward()
            totals += values.detach()
        seen += n
    assert seen == a.length
    if evaluate:
        return scores.finish("fixed_train")
    logs = scores.finish("train_jump" if a.one_jump else "train_interpolated", True)
    if a.one_jump:
        logs["train/visual_t_zero_fraction"] = float(data.reduce_sum(zero_count)) / nvis
    logs.update(
        {
            "train/" + name: value
            for name, value in zip(NAMES, data.reduce_sum(totals).tolist())
        }
    )
    logs["train/loss"] = sum(logs["train/" + k] for k in NAMES)
    logs.update(
        {
            "train/" + k: v
            for k, v in zip(
                ("images", "video_blocks", "music_blocks", "valid_audio_samples"),
                counts[:4],
            )
        }
    )
    logs["train/av_blocks"] = counts[7]
    return logs


def launch(a):
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device("cuda", local)
    torch.manual_seed(a.seed)
    packs = data.MediaPacks(
        [("image", a.image), ("music", a.music), *(("video", v) for v in a.video)],
        a.length,
        a.span,
        a.seed,
        a.image_repeat,
    )
    packs.shuffle_sources_after = 0
    total = math.ceil(packs.total * a.epochs / (world * a.length))
    net = OmniV2().to(device)
    cfg = dict(
        model=asdict(net.config),
        manifests=packs.digests,
        world=world,
        positions=packs.total,
        steps=total,
        params=sum(p.numel() for p in net.parameters()),
        **{
            k: v for k, v in vars(a).items() if k not in ("resume", "out", "stop_after")
        },
    )
    if not a.one_jump:
        cfg.pop("one_jump")  # preserve standard V2 checkpoint compatibility
    if rank == 0:
        print(json.dumps(cfg), flush=True)
    params = list(net.parameters())
    codec = list(net.visual.parameters())
    audio = [*net.audio.parameters(), *net.sound.parameters()]
    ids = {id(p) for p in codec + audio}
    main = [p for p in params if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": ps} for ps in (main, codec, audio)], fused=True)
    step = 0
    path = Path(a.out)
    path.mkdir(exist_ok=True, parents=True)
    ck = path / "checkpoint.pt"
    if a.resume:
        state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
        if cfg != state["config"]:
            raise ValueError("Run configuration changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        del state
    elif ck.exists() or (path / "metrics.jsonl").exists():
        raise FileExistsError("Use a new output directory or --resume")
    torch.hub.set_dir(a.perceptual_cache)
    metric = (
        data.LPIPS(net="squeeze", verbose=False).to(device).eval().requires_grad_(False)
    )
    if world > 1:
        for p in net.parameters():
            dist.broadcast(p.detach(), 0)

    def barrier():
        if world > 1:
            dist.barrier()

    def log(row):
        if rank == 0:
            s = json.dumps(dict(step=step, **row), allow_nan=False)
            print(s, flush=True)
            with (path / "metrics.jsonl").open("a") as f:
                f.write(s + "\n")

    with ThreadPoolExecutor(1) as worker, ThreadPoolExecutor(a.workers) as readers:

        def load(i):
            return data.load_cpu_pack(packs, i, a.edge, readers)

        @torch.no_grad()
        def evaluate():
            net.eval()
            result = objective(net, metric, fixed, 0, a, 1, device, evaluate=True)
            net.train()
            return result

        if rank == 0:
            fixed = load(0)
            if not step:
                log(evaluate())
        barrier()
        stop = min(total, a.stop_after or total)
        future = worker.submit(load, step * world + rank)
        while step < stop:
            begin = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            idx = step * world + rank
            torch.manual_seed(a.seed + idx + 1)
            pack = future.result()
            step += 1
            if step < stop:
                future = worker.submit(load, idx + world)
            factor = min(step / a.warmup, 1.0) * (
                0.55
                + 0.45
                * math.cos(math.pi * max(0, step - a.warmup) / max(1, total - a.warmup))
            )
            for group, rate in zip(opt.param_groups, (a.lr, a.codec_lr, a.audio_lr)):
                group["lr"] = rate * factor
            opt.zero_grad(set_to_none=True)
            logs = objective(net, metric, pack, idx, a, world, device)
            data.sync_gradients(params, device)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if step == 1 or step % 16 == 0:
                for k, m in [
                    ("compress", net.reader),
                    ("dit", net.dit),
                    ("fusion", net.fuse),
                    ("audio", net.sound),
                    ("codec", net.visual),
                ]:
                    grads = [
                        p.grad.norm() for p in m.parameters() if p.grad is not None
                    ]
                    if grads:
                        logs["audit/" + k + "_grad"] = torch.stack(grads).norm().item()
            if step == 1:
                probes = {
                    "queries": net.reader.queries,
                    "dit_start": net.dit.blocks[0].mod.weight,
                    "dit_end": net.dit.blocks[-1].mod.weight,
                    "fusion": net.fuse.weight,
                    "audio_head": net.sound.read.weight,
                    "audio_encoder": net.audio.analysis.weight,
                    "visual_encoder": net.visual.analysis.weight,
                }
                before = {
                    k: p.detach().clone()
                    for k, p in probes.items()
                    if p.grad is not None
                }
            opt.step()
            if step == 1:
                for key, old in before.items():
                    logs[f"audit/{key}_delta"] = (
                        (probes[key].detach() - old).norm().item()
                    )
            torch.cuda.synchronize()
            elapsed = time.monotonic() - begin
            logs.update(
                {
                    "train/epoch": step * world * a.length / packs.total,
                    "train/lr": a.lr * factor,
                    "train/codec_lr": a.codec_lr * factor,
                    "train/audio_lr": a.audio_lr * factor,
                    "train/grad_norm": norm.item(),
                    "train/seconds": elapsed,
                    "train/positions_per_second": world * a.length / elapsed,
                    "train/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            )
            if step in (8, 32) or step % a.eval_every == 0 or step == stop:
                if rank == 0:
                    logs.update(evaluate())
                    tmp = ck.with_suffix(".tmp")
                    torch.save(
                        dict(
                            config=cfg,
                            step=step,
                            model=net.state_dict(),
                            optimizer=opt.state_dict(),
                        ),
                        tmp,
                    )
                    tmp.replace(ck)
                barrier()
            log(logs)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("image", "music", "perceptual-cache", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--video", action="append", required=True)
    for k, v in dict(
        length=128,
        span=4,
        seed=1981,
        edge=192,
        image_repeat=8,
        epochs=20,
        warmup=128,
        workers=3,
        eval_every=64,
        eval_steps=2,
        stop_after=0,
        lr=0.0001,
        codec_lr=0.00003,
        audio_lr=0.0005,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument(
        "--one-jump",
        action="store_true",
        help="25% pure noise, otherwise a detached Euler step from 0 to t",
    )
    p.add_argument("--resume", action="store_true")
    launch(p.parse_args())
