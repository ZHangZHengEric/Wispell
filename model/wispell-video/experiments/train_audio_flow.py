"""Standalone training on the same train manifests as the continuous codec."""

import argparse
from contextlib import nullcontext
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import json
import math
from pathlib import Path
import random
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset
from wispell_video.audio_tokenizer import AudioFlowTokenizer
from wispell_video.causal_audio import CausalAudioTokenizer, MusicMarkers
from wispell_video.continuous_codecs import ContinuousAudioCodec


class MultiMel(torch.nn.Module):
    """Mean log-magnitude error, 24 kHz. One independent block per row."""
    def __init__(self):
        super().__init__()
        self.scales = (256, 512, 1024)
        for n in self.scales:
            hz = torch.linspace(0, 12000, n // 2 + 1)
            edges = 700 * (torch.logspace(0, math.log10(1 + 12000 / 700), n // 8 + 2) - 1)
            ramp = (hz[:, None] - edges[:-1]) / edges.diff()
            filters = torch.minimum(ramp[:, :-1], 1 - ramp[:, 1:]).clamp_min(0)
            self.register_buffer(f"bank{n}", filters / filters.sum(0).clamp_min(1e-6))
            self.register_buffer(f"win{n}", torch.hann_window(n))

    def forward(self, pred, ref):
        wave = torch.cat([pred, ref], 0).float()
        losses = []
        for n in self.scales:
            fft = torch.stft(wave, n, n // 4, window=getattr(self, f"win{n}"), return_complex=True)
            mel = fft.abs().transpose(1, 2) @ getattr(self, f"bank{n}")
            a, b = (mel + 1e-3).log().chunk(2)
            losses.append((a - b).abs().mean((1, 2)))
        return torch.stack(losses).mean(0)


class Clips(Dataset):
    def __init__(self, a):
        from train_standalone_codec import sources

        a.kind = "audio"
        self.a = a
        self.items = []
        self.counts = Counter()
        for kind, path, pos, length in sources(a, "train"):
            unit = 4000 if kind == "audio" else 1
            self.counts[kind] += length // unit
            for j in range(0, length // unit, a.span - 1):
                left = int(j > 0)
                n = min(a.span - 1, length // unit - j)
                self.items.append(
                    ((kind, path, pos + (j - left) * unit, (n + left) * unit), left)
                )
        random.Random(a.seed).shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from train_standalone_codec import load

        item, left = self.items[index]
        _, x, valid = load(self.a, item)
        mask = valid.reshape(-1, 4000).all(-1)
        mask[:left] = False
        return x.flatten(), mask


@torch.no_grad()
def probe(m, codec, z, x, rates=(1, 2, 4, 8, 16, 32)):
    ids = m.encode(z)
    noise = torch.randn(
        z.shape,
        device=z.device,
        generator=torch.Generator(device=z.device).manual_seed(71),
    )
    out = {}
    for k in (0, *rates):
        y = z if not k else m.decode(ids[..., :k], 8, noise)
        wav = codec.decode(codec.stats.restore(y))[0]
        out[f"probe/snr_{k or 'codec'}"] = float(
            10
            * torch.log10(x.square().sum() / (wav - x).square().sum().clamp_min(1e-10))
        )
    return out


def main():
    p = argparse.ArgumentParser()
    for key in ["codec", "manifests", "audio-set", "out"]:
        p.add_argument("--" + key, required=True)
    for key, val in dict(
        epochs=20, span=65, batch=512, seed=41, workers=8, save=1024
    ).items():
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--sequence", type=int, default=1)
    p.add_argument("--rates", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32],
                   help="Uniform FSQ prefix lengths. For the old baseline use --rates 4 8 16 32.")
    p.add_argument("--tokenizer")
    p.add_argument("--id-embedding", action="store_true")
    p.add_argument("--mel-weight", type=float, default=0.)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--prefix-mix", action="store_true",
                   help="75%% uniform 1..32 and 25%% full prefix. --rates controls evaluation.")
    p.add_argument("--schedule", choices=["uniform", "zero", "det"], default="uniform")
    p.add_argument("--reset-prob", type=float, default=0.)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sweep-refs")
    p.add_argument("--monitor-gpu", action="store_true")
    a = p.parse_args()
    if min(a.accum,a.warmup,a.log_every)<1 or a.peak_lr<=0:
        p.error("invalid optimizer schedule")
    if not 0 <= a.reset_prob <= 1 or (a.reset_prob and a.sequence == 1):
        p.error("reset probability requires a causal sequence and must be in [0, 1]")
    if sorted(set(a.rates)) != a.rates or not 1 <= a.rates[0] <= a.rates[-1] <= 32:
        p.error("--rates must be strictly increasing integers in [1, 32]")
    if a.sequence == 1 and a.schedule != "uniform":
        p.error("mixed schedules require causal training")
    length = a.sequence
    assert 1 <= length <= a.batch and a.batch % length == 0
    causal = length > 1
    markers = MusicMarkers(a.tokenizer) if causal else None
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    assert world == int(os.environ["LOCAL_WORLD_SIZE"])
    root = Path(a.out)
    if not rank:
        root.mkdir(parents=True, exist_ok=False)
    demo = None
    if causal and not rank:
        # Exactly reproduce baseline rank 0's first intact probe.
        import copy

        old = copy.copy(a)
        old.span = 65
        first = Clips(old)
        for i in range(0, len(first), world):
            x, mask = first[i]
            if mask[:17].all():
                demo_x = x[None, :64000].clone()
                break
    clips = Clips(a)
    count = sum(clips.counts.values())
    clips.items = clips.items[rank::world]
    loader = DataLoader(
        clips,
        batch_size=max(1, 1040 // a.span),
        num_workers=a.workers,
        pin_memory=True,
        prefetch_factor=2,
    )
    it = iter(loader)
    codec = ContinuousAudioCodec()
    codec.load_state_dict(
        torch.load(a.codec, map_location="cpu", weights_only=True)["model"]
    )
    codec.requires_grad_(False).eval().cuda()
    if causal and not rank:
        demo_x = demo_x.cuda()
        demo = (codec.stats.normalize(codec.encode(demo_x)[0]), demo_x)
    m = (CausalAudioTokenizer(length, a.id_embedding, a.schedule == "det")
         if causal else AudioFlowTokenizer(a.id_embedding)).cuda()
    mel = MultiMel().cuda() if a.mel_weight else None
    if not rank:
        import hashlib
        h = hashlib.sha256()
        for name, param in m.named_parameters():
            if "deterministic_marker" not in name:
                h.update(param.detach().cpu().numpy().tobytes())
        print("shared init", h.hexdigest())
    ddp = DistributedDataParallel(m, device_ids=[rank])
    torch.manual_seed(a.seed + rank)
    opt = torch.optim.AdamW(
        m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    path = Path("/dev/shm") / f"wispell-{os.getuid()}-{os.environ['MASTER_PORT']}.half"
    if not rank:
        path.touch(exist_ok=False, mode=0o600)
    dist.barrier()
    cache = torch.from_file(
        str(path), shared=True, size=count * (4096 + int(causal) + (4000 if mel else 0)
                                             + (4096 if a.reset_prob else 0)), dtype=torch.float16
    ).reshape(count, -1)
    dist.barrier()
    if not rank:
        path.unlink()
        print(vars(a), clips.counts, "params", sum(p.numel() for p in m.parameters()))
    step = n = 0
    batch = a.batch * world
    resets = torch.Generator(device="cuda").manual_seed(7301 + rank)

    def shuffled(start, stop, epoch):
        g = torch.Generator().manual_seed(a.seed + epoch * 10**7 + start)
        if causal:
            groups, tail = divmod(stop - start, length)
            order = torch.randperm(groups, generator=g) * length + start
            if tail:
                order = torch.cat([order, torch.tensor([stop - tail])])
            for group in order.split(batch // length):
                rows = group[:, None] + torch.arange(length)
                real = min(stop - start, batch)
                start += real
                take = rows[rank::world]
                if not len(take):
                    take = torch.full_like(rows[:1], stop)
                valid = take < stop
                data = cache[take.clamp_max(stop - 1)].cuda().float()
                starts = data[..., 4096].bool()
                latent = data[..., :4096]
                if a.reset_prob:
                    starts[:, 0] = True
                    starts |= torch.rand(starts.shape, device="cuda", generator=resets) < a.reset_prob
                    latent = torch.where(starts.unsqueeze(-1), data[..., -4096:], latent)
                segment = markers.segments(markers.pack(starts))
                yield (
                    latent.reshape(*take.shape, 32, 128),
                    real,
                    valid.cuda(),
                    segment,
                    data[..., 4097:8097] if mel else None,
                )
            return
        order = torch.randperm(stop - start, generator=g) + start
        for idx in order.split(batch):
            if not len(idx):
                continue
            # Give all ranks a backward pass even for a partial final minibatch.
            take = idx[rank::world]
            z = cache[take if len(take) else idx[:1]].cuda().float()
            yield z[:, :4096].reshape(-1, 32, 128), len(idx), len(take), None, z[:, 4096:] if mel else None

    cache_complete = False
    def batches(epoch):
        nonlocal n, demo, cache_complete
        if epoch:
            yield from shuffled(0, n, epoch)
            return
        start = 0
        rounds = torch.tensor(len(loader), device="cuda")
        dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
        rounds = rounds.item()
        for offset in range(0, rounds, 16):
            parts = []
            for _ in range(min(16, len(loader) - offset)):
                x, mask = next(it)
                x = x.cuda(non_blocking=True)
                z = codec.stats.normalize(codec.encode(x)[0])
                if demo is None and mask[:, :17].all(1).any():
                    row = int(mask[:, :17].all(1).int().argmax())
                    demo = (
                        z[row : row + 1, :16].clone(),
                        x[row : row + 1, :64000].clone(),
                    )
                data = z.flatten(2)
                if causal:
                    starts = ~torch.nn.functional.pad(mask[:, :-1], (1, 0), value=False)
                    data = torch.cat([data, starts.cuda().float().unsqueeze(-1)], -1)
                if mel:
                    data = torch.cat([data, x.reshape(len(x), -1, 4000)], -1)
                if a.reset_prob:
                    # Codec convolutional history spans <4000 samples and attention
                    # is block-local. Only the first block needs a cold encoding.
                    cold = codec.stats.normalize(codec.encode(x.reshape(-1, 4000))[0])
                    data = torch.cat([data, cold.reshape(len(x), -1, 4096)], -1)
                parts.append(data[mask.cuda()].half())
            good = torch.cat(parts).cpu() if parts else cache[:0]
            if not torch.isfinite(good).all():
                raise ValueError("nonfinite latent")
            sizes = torch.zeros(world, dtype=torch.long, device="cuda")
            sizes[rank] = len(good)
            dist.all_reduce(sizes)
            sizes = sizes.tolist()
            left = n + sum(sizes[:rank])
            cache[left : left + len(good)].copy_(good)
            n += sum(sizes)
            dist.barrier()
            cache_complete = offset + 16 >= rounds
            stop = n if offset + 16 >= rounds else n - (n - start) % batch
            yield from shuffled(start, stop, epoch)
            start = stop
        print("cached blocks", n, "hours", n / 21600)

    def save():
        if rank:
            return
        tmp = root / "saving.tmp"
        torch.save(
            dict(
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                epoch=progress,
                step=step,
                config=vars(a),
            ),
            tmp,
        )
        tmp.replace(root / "latest.pt")
        if causal and step in (1024, 4096, 8192, 16384):
            torch.save(m.state_dict(), root / f"model-{step}.pt")

    rates = torch.tensor(a.rates, device="cuda")
    tic = time.monotonic()
    seen = 0
    if not rank and a.monitor_gpu:
        from audio_gpu_monitor import GpuMonitor
        monitor = GpuMonitor()
    capacity = batch * a.accum
    for epoch in range(a.epochs):
        blocks = 0
        done = 0
        for z, total, valid_count, segment, reference in batches(epoch):
            if not blocks:
                step += 1
                opt.zero_grad(set_to_none=True)
                logging = step == 1 or step % a.log_every == 0 or step == a.max_steps
                if logging:
                    hist = torch.zeros(8192, device="cuda")
                    sums = torch.zeros(7, device="cuda")
            blocks += total
            done += total
            seen += total
            sync = blocks == capacity or total < batch or (epoch and done == n) or (not epoch and done == count)
            # On the first pass only the last chunk may end after invalid input rows.
            sync = sync or (not epoch and cache_complete and done == n)
            progress = epoch + done / (n if epoch else count)
            lr = a.peak_lr * min(step / a.warmup, 1) * (
                0.1 + 0.9 * (1 + math.cos(math.pi * progress / a.epochs)) / 2)
            opt.param_groups[0]["lr"] = lr
            if a.prefix_mix:
                keep = torch.randint(1, 33, z.shape[:-2], device="cuda")
                keep.masked_fill_(torch.rand_like(keep, dtype=torch.float32) < 0.25, 32)
            else:
                keep = rates[torch.randint(len(a.rates), z.shape[:-2], device="cuda")]
            t = torch.rand(z.shape[:-2], device="cuda")
            eps = torch.randn_like(z)
            deterministic = None
            if causal:
                special = torch.rand_like(t) < 0.25
                if a.schedule == "zero":
                    t = t.masked_fill(special, 0.)
                elif a.schedule == "det":
                    deterministic = special
            with nullcontext() if sync else ddp.no_sync():
                with torch.autocast("cuda", torch.bfloat16):
                    if causal:
                        result = ddp(z, keep, t, eps, segment, deterministic, endpoint=bool(mel))
                        err, ids = result[:2]
                        loss = (err * valid_count).sum() * world / capacity
                    else:
                        result = ddp(z, keep, t, eps, endpoint=bool(mel))
                        err, ids = result[:2]
                        loss = err[:valid_count].sum() * world / capacity
                    if mel:
                        wav = codec.decode(codec.stats.restore(result[2].reshape(-1, 1, 32, 128)))[0]
                flow_loss = loss.detach()
                if mel:
                    per_block = mel(wav, reference.reshape(-1, 4000)).reshape_as(err)
                    spectral = ((per_block * valid_count).sum() if causal else per_block[:valid_count].sum()) * world / capacity
                    loss = loss + a.mel_weight * spectral
                loss.backward()
            if logging:
                with torch.no_grad():
                    sums[0] += flow_loss * capacity / world
                    if mel:
                        sums[1] += spectral.detach() * capacity / world
                    if a.reset_prob:
                        sums[2] += ((segment[:, 1:] != segment[:, :-1]) & valid_count[:, 1:]).sum()
                    if deterministic is not None:
                        sums[3] += (err * valid_count * ~deterministic).sum()
                        sums[4] += (err * valid_count * deterministic).sum()
                        sums[5] += (valid_count & deterministic).sum()
                    ids, keep = (ids[valid_count], keep[valid_count]) if causal else (ids[:valid_count], keep[:valid_count])
                    valid = ids[torch.arange(32,device="cuda")[None] < keep[:,None]]
                    hist.scatter_add_(0,valid,torch.ones_like(valid,dtype=torch.float))
            if not sync:
                continue
            if blocks != capacity:
                torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None],capacity/blocks)
            if step == 1:
                for name, param in m.named_parameters():
                    if name in ("encoder.inp.weight", "flow.code.weight", "flow.id_embedding.weight"):
                        print("gradient", name, param.grad.norm().item())
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            used, blocks = blocks, 0
            if logging:
                dist.all_reduce(hist)
                dist.all_reduce(sums)
                metrics = {
                    "step":step, "train/epoch":progress, "train/lr":lr,
                    "train/update_blocks":used, "train/regression_mse":sums[0].item()/used,
                    "train/grad_norm":norm.item(), "train/active_ids":(hist>0).sum().item(),
                    "train/blocks_s":seen/(time.monotonic()-tic),
                }
                if mel:
                    metrics["train/log_mel"] = sums[1].item()/used
                if a.reset_prob:
                    metrics["train/internal_starts_per_block"] = sums[2].item()/used
                if deterministic is not None:
                    metrics["train/flow_mse"] = sums[3].item()/max(used-sums[5].item(),1)
                    metrics["train/det_mse"] = sums[4].item()/max(sums[5].item(),1)
                    metrics["train/det_fraction"] = sums[5].item()/used
                else:
                    metrics["train/flow_mse"] = metrics["train/regression_mse"]
                metrics["train/loss"] = metrics["train/regression_mse"] + a.mel_weight * metrics.get("train/log_mel", 0)
                if not rank and a.monitor_gpu:
                    metrics.update(monitor.metrics())
                if step == 1 or step % 1000 == 0:
                    if demo is not None and not rank:
                        metrics.update(probe(m, codec, *demo, rates=a.rates))
                if not rank and a.sweep_refs and step % 10000 == 0:
                    from sweep_audio_history import sweep
                    metrics.update(sweep(m, codec, mel, a.sweep_refs, root, step))
                if not rank:
                    print(json.dumps(metrics))
                if not rank:
                    with (root / "metrics.jsonl").open("a") as f:
                        print(json.dumps(metrics), file=f)
                tic = time.monotonic()
                seen = 0
            if step == a.max_steps:
                save()
                dist.barrier()
                dist.destroy_process_group()
                print("finished", step)
                return
            if step % a.save == 0 or step in (10,100):
                save()
        assert done == n and n > 0 and not blocks
        save()
    dist.destroy_process_group()
    print("finished", step)


if __name__ == "__main__":
    main()
