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
    for k in ((0,) if getattr(m, "residual", False) else (0, *rates)):
        y = z if not k else m.decode(ids[..., :k], 8, noise)
        wav = codec.decode(codec.stats.restore(y))[0]
        out[f"probe/snr_{k or 'codec'}"] = float(
            10
            * torch.log10(x.square().sum() / (wav - x).square().sum().clamp_min(1e-10))
        )
    if getattr(m, "residual", False):
        for steps, label in [(0, "direct"), (8, "flow8")]:
            for k in rates:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                y = m.decode(ids[..., :k], steps, noise)
                wav = codec.decode(codec.stats.restore(y))[0]
                end.record()
                end.synchronize()
                out[f"speed/{label}_ms_per_block_{k}"] = start.elapsed_time(end) / z.size(1)
                out[f"probe/{label}_snr_{k}"] = float(10 * torch.log10(
                    x.square().sum() / (wav-x).square().sum().clamp_min(1e-10)))
    return out


def main():
    p = argparse.ArgumentParser()
    for key in ["codec", "manifests", "audio-set", "out"]:
        p.add_argument("--" + key, required=True)
    for key, val in dict(
        epochs=20, span=65, batch=512, seed=41, workers=8, save=1024
    ).items():
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--dual-history", action="store_true")
    p.add_argument("--residual64", action="store_true")
    p.add_argument("--direct-same-layer", action="store_true")
    p.add_argument("--flow-shape", nargs=2, type=int, metavar=("WIDTH", "DEPTH"))
    p.add_argument("--large120", action="store_true")
    p.add_argument("--isolate-flow", action="store_true")
    p.add_argument("--history-blocks", type=int, help="Maximum earlier blocks per causal read")
    p.add_argument("--sequence", type=int, default=1)
    p.add_argument("--rates", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32],
                   help="Uniform FSQ prefix lengths. For the old baseline use --rates 4 8 16 32.")
    p.add_argument("--tokenizer")
    p.add_argument("--id-embedding", action="store_true")
    p.add_argument("--decoder-only-mel", action="store_true")
    p.add_argument("--flow-mel-weight", type=float)
    p.add_argument("--mel-weight", type=float, default=0.)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--prefix-mix", action="store_true",
                   help="75%% uniform 1..32 and 25%% full prefix. --rates controls evaluation.")
    p.add_argument("--schedule", choices=["uniform", "zero", "det"], default="uniform")
    p.add_argument("--reset-prob", type=float, default=0.)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--resume-epoch", type=str)
    p.add_argument("--overfit-ref-clock", type=int, default=0,
                   help="Repeat three sweep references using the original blocks-per-epoch LR clock")
    p.add_argument("--flow-only-from", help="Fork a Dual64 checkpoint into a fresh run")
    p.add_argument("--adaptive-det", action="store_true")
    p.add_argument("--det-weight", type=float, default=1.0)
    p.add_argument("--monitor-fsq", action="store_true")
    p.add_argument("--archive-epochs", type=int, default=0)
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sweep-refs")
    p.add_argument("--monitor-gpu", action="store_true")
    p.add_argument("--residual-scale", choices=["none", "ema", "predict"], default="none")
    a = p.parse_args()
    if (a.large120 or a.isolate_flow or a.direct_same_layer or a.flow_shape) and not a.residual64:
        p.error("large120 and flow isolation require residual64")
    scaled = a.residual_scale != "none"
    if scaled and (not a.residual64 or a.dual_history or not a.mel_weight):
        p.error("scale comparison requires residual64, Mel and single-history training")
    if min(a.accum,a.warmup,a.log_every)<1 or a.peak_lr<=0:
        p.error("invalid optimizer schedule")
    if not 0 <= a.reset_prob <= 1 or (a.reset_prob and a.sequence == 1):
        p.error("reset probability requires a causal sequence and must be in [0, 1]")
    if a.overfit_ref_clock and not (a.flow_only_from and a.sweep_refs and a.reset_prob and a.overfit_ref_clock > 0):
        p.error("overfit references require Flow-only, sweep files and history resets")
    if a.flow_only_from and (not a.dual_history or a.resume_epoch):
        p.error("Flow-only requires dual history and a separate output directory")
    if a.dual_history:
        if not (a.residual64 and a.monitor_fsq and a.mel_weight and a.sequence % 4 == 0 and a.det_weight == 1):
            p.error("dual history needs residual64, monitor-fsq, mel, length multiple of four and unit branch weights")
        from audio_dual_history import dual_loss, summarize, by_prefix, evaluate
    observed = a.residual64 and not a.dual_history and bool(a.mel_weight)
    if a.decoder_only_mel and not (observed and a.isolate_flow and not scaled and a.schedule == "det"):
        p.error("--decoder-only-mel requires isolated residual64 with Mel and det schedule")
    if a.flow_mel_weight is not None and not (observed and a.schedule == "det" and math.isfinite(a.flow_mel_weight) and a.flow_mel_weight >= 0):
        p.error("separate Flow Mel weight requires residual64 det with Mel and a nonnegative finite weight")
    if observed:
        from audio_dual_history import accumulate_observed, by_prefix
    slots = 64 if a.residual64 else 32
    if a.residual64 and (a.sequence <= 1 or a.schedule != "det" or a.adaptive_det
                         or a.id_embedding or not a.prefix_mix):
        p.error("residual64 requires causal fixed det, prefix mix and no embedding")
    if sorted(set(a.rates)) != a.rates or not 1 <= a.rates[0] <= a.rates[-1] <= slots:
        p.error("--rates must be strictly increasing integers within the prefix budget")
    if a.sequence == 1 and a.schedule != "uniform":
        p.error("mixed schedules require causal training")
    length = a.sequence
    if a.history_blocks is not None and not 1 <= a.history_blocks < length:
        p.error("history window must be positive and shorter than --sequence")
    if not math.isfinite(a.det_weight) or a.det_weight <= 0:
        p.error("--det-weight must be positive and finite")
    if a.det_weight != 1 and (a.schedule != "det" or a.adaptive_det):
        p.error("fixed Det weight requires --schedule det without --adaptive-det")
    if a.monitor_fsq and length == 1:
        p.error("FSQ monitoring requires causal training")
    if a.adaptive_det and (a.schedule != "det" or a.accum != 1):
        p.error("adaptive Det needs --schedule det --accum 1")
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
    # Only continue inside an existing run at its latest complete epoch.
    if not rank and a.resume_epoch and root.exists():
        archive = Path(a.resume_epoch)
        if archive.parent.resolve() != root.resolve() or not archive.samefile(root / "latest.pt"):
            raise ValueError("in-place resume requires the latest epoch checkpoint")
    elif not rank:
        root.mkdir(parents=True, exist_ok=False)
    demo = None
    paired_cache = scaled and world == 1 and a.accum == 2
    if a.overfit_ref_clock:
        import soundfile as sf
        refs = [sf.read(Path(a.sweep_refs)/f"{i}-ref.wav", dtype="float32") for i in (1,2,3)]
        if not all(sr == 24000 and wave.shape == (192000,) for wave, sr in refs):
            raise ValueError("expected three 8-second mono 24kHz files")
        demo_x = torch.stack([torch.from_numpy(wave) for wave,_ in refs]).cuda()
        count = demo_x.numel() // 4000
    else:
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
        # Reproduce the order in the original 2-rank cache (16 batches per rank).
        if paired_cache:
            span = 32 * max(1, 1040 // a.span)
            clips.items = [item for start in range(0,len(clips.items),span)
                           for parity in (0,1) for item in clips.items[start+parity:start+span:2]]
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
    if causal and (not rank or a.overfit_ref_clock):
        demo_x = demo_x.cuda()
        demo = (codec.stats.normalize(codec.encode(demo_x)[0]), demo_x)
    m = (CausalAudioTokenizer(length, a.id_embedding, a.schedule == "det", slots=slots, residual=a.residual64, residual_scale=a.residual_scale,
                              large120=a.large120, isolate_flow=a.isolate_flow,
                              direct_same_layer=a.direct_same_layer, flow_shape=a.flow_shape, history_blocks=a.history_blocks)
         if causal else AudioFlowTokenizer(a.id_embedding)).cuda()
    if causal:
        a.history_blocks = m.history_blocks
    mel = MultiMel().cuda() if a.mel_weight else None
    if not rank:
        import hashlib
        h = hashlib.sha256()
        for name, param in m.named_parameters():
            if "deterministic_marker" not in name and not name.startswith("scale_head."):
                h.update(param.detach().cpu().numpy().tobytes())
        print("shared init", h.hexdigest())
    if a.flow_only_from:
        for name, param in m.named_parameters():
            param.requires_grad_(name.startswith(("flow.", "dec_read.", "base_condition.")))
    ddp = DistributedDataParallel(m, device_ids=[rank])
    torch.manual_seed(a.seed + rank)
    opt = torch.optim.AdamW(
        m.parameters(), lr=3e-4, betas=(0.9, 0.99 if a.residual64 else 0.95), weight_decay=0.01, fused=True
    )
    if a.overfit_ref_clock:
        warm = demo[0].reshape(count,4096)
        cold = codec.stats.normalize(codec.encode(demo_x.reshape(count,4000))[0]).reshape(count,4096)
        starts = (torch.arange(count, device="cuda") % 48 == 0)[:,None]
        cache = torch.cat([warm, starts, demo_x.reshape(count,4000), cold], dim=1).half()
        assert torch.isfinite(cache).all()
    else:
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
    step = n = start_epoch = 0
    det_weight = 4.0 if a.adaptive_det else a.det_weight
    ema = None
    resume_fraction = 0.
    if a.resume_epoch or a.flow_only_from:
        ck = torch.load(a.resume_epoch or a.flow_only_from, map_location="cpu", weights_only=True)
        start_epoch = int(ck["epoch"])
        if a.flow_only_from:
            for key in ("dual_history", "batch", "accum", "seed", "sequence", "span", "reset_prob",
                        "mel_weight", "epochs", "warmup", "peak_lr", "codec", "manifests", "audio_set"):
                if ck["config"][key] != vars(a)[key]:
                    raise ValueError(f"mismatched {key}")
            resume_fraction = ck["epoch"] - start_epoch
            if not 0 < start_epoch < a.epochs or a.max_steps <= ck["step"] or world != 2:
                raise ValueError("expected a two-rank fork and a later absolute stop step")
        elif not 0 < start_epoch == ck["epoch"] < a.epochs:
            raise ValueError("resume requires a completed epoch")
        step = ck["step"]
        if (root/"metrics.jsonl").exists():
            with (root/"metrics.jsonl").open() as rows:
                if any(json.loads(line)["step"] > step for line in rows):
                    raise ValueError("existing metrics extend beyond resume checkpoint")
        state = ck["model"]
        optim = ck["optimizer"]
        if ck["config"]["id_embedding"] and not a.id_embedding:
            # The old optimizer was built from m.parameters() in module order.
            names = [name for name in state if name in dict(m.named_parameters()) or name == "flow.id_embedding.weight"]
            group = optim["param_groups"][0]["params"]
            assert len(names) == len(group)
            removed = group.pop(names.index("flow.id_embedding.weight"))
            optim["state"].pop(removed)
            del state["flow.id_embedding.weight"]
        m.load_state_dict(state, strict=True)
        opt.load_state_dict(optim)
        for p in m.parameters():
            assert opt.state[p]["exp_avg"].shape == p.shape
        if a.adaptive_det and ck.get("det_ema") is not None:
            ema = ck["det_ema"].cuda()
            det_weight = ck["det_weight"]
        print("resuming", start_epoch, step, "adam states", len(opt.state))
        del ck, state, optim
        torch.manual_seed(a.seed + rank + step)
    enc = [p for name,p in m.named_parameters() if name.startswith(("encoder.", "enc_read."))]
    if a.monitor_fsq:
        decoder = [p for name,p in m.named_parameters() if not name.startswith(("encoder.", "enc_read."))]
        fsq_inputs = []
        def capture_fsq(module, args):
            fsq_inputs.append(args[0].detach())
        def grad_norm(params):
            return torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
        clip_count = torch.zeros((), device="cuda")
        clip_steps = 0
    def encoder_norm(loss):
        grads = torch.autograd.grad(loss, enc, retain_graph=True)
        flat = torch.cat([v.flatten() for v in grads])
        dist.all_reduce(flat)
        return flat.norm() / world
    batch = a.batch * world
    resets = torch.Generator(device="cuda").manual_seed(7301 + rank)

    def shuffled(start, stop, epoch):
        g = torch.Generator().manual_seed(a.seed + epoch * 10**7 + start)
        if causal:
            groups, tail = divmod(stop - start, length)
            order = torch.randperm(groups, generator=g) * length + start
            if tail:
                order = torch.cat([order, torch.tensor([stop - tail])])
            if paired_cache:
                # The two microbatches correspond to old ranks 0 and 1.
                order = torch.cat([part.view(-1, 2).T.reshape(-1) if len(part) % 2 == 0
                                   else torch.cat((part[::2],part[1::2]))
                                   for part in order.split(capacity // length)])
            if epoch == start_epoch and resume_fraction:
                start = round(resume_fraction * n)
                order = order[start // length:]
            for group in order.split(batch // length):
                rows = group[:, None] + torch.arange(length)
                real = min(stop - start, batch)
                start += real
                take = rows[rank::world]
                if not len(take):
                    take = torch.full_like(rows[:1], stop)
                valid = take < stop
                indices = take.clamp_max(stop - 1)
                if a.overfit_ref_clock:
                    indices = indices.remainder(count).cuda()
                data = cache[indices].cuda().float()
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
        chunk = 32 if paired_cache else 16
        for offset in range(0, rounds, chunk):
            parts = []
            for _ in range(min(chunk, len(loader) - offset)):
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
            cache_complete = offset + chunk >= rounds
            alignment = capacity if paired_cache else batch
            stop = n if offset + chunk >= rounds else n - (n - start) % alignment
            if not start_epoch:
                yield from shuffled(start, stop, epoch)
            elif not rank and offset % 320 == 0:
                print("rebuilding cache", n, count)
            start = stop
        print("cached blocks", n, "hours", n / 21600)

    best_mel = float("inf")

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
                det_weight=det_weight, det_ema=ema,
            ),
            tmp,
        )
        tmp.replace(root / "latest.pt")
        if a.archive_epochs and progress.is_integer() and int(progress) % a.archive_epochs == 0:
            archive = root / f"epoch-{int(progress)}.pt"
            if not archive.exists():
                os.link(root / "latest.pt", archive)
        if a.archive_epochs and step % 10000 == 0:
            archive = root / f"sweep-{step}.pt"
            if not archive.exists():
                os.link(root / "latest.pt", archive)
        if causal and step in (1024, 4096, 8192, 16384):
            torch.save(m.state_dict(), root / f"model-{step}.pt")

    rates = torch.tensor(a.rates, device="cuda")
    tic = time.monotonic()
    seen = 0
    if not rank and a.monitor_gpu:
        from audio_gpu_monitor import GpuMonitor
        monitor = GpuMonitor()
    if a.dual_history:
        direct_params = [p for name,p in m.named_parameters() if name.startswith(("direct.", "direct_read."))]
        flow_params = [p for name,p in m.named_parameters() if name.startswith(("flow.", "dec_read.", "base_condition."))]
        groups = [enc, direct_params, flow_params]
        assert sum(map(len, groups)) == len(list(m.parameters()))
        clip_count = torch.zeros(3, device="cuda")
        window = torch.zeros(2, 2, 64, 3, device="cuda")
    if observed:
        window = torch.zeros(2, 2, slots, 3, device="cuda")
    capacity = batch * a.accum
    if a.overfit_ref_clock:
        n = a.overfit_ref_clock
        cache_complete = True
    elif start_epoch:
        for _ in batches(0):
            raise RuntimeError("unexpected training during cache rebuild")
        tic = time.monotonic()
    skip = round(resume_fraction * n)
    if a.flow_only_from:
        if skip % capacity or step != start_epoch * math.ceil(n/capacity) + skip // capacity:
            raise ValueError("cache layout does not match checkpoint progress")
        print("Flow-only fork", step, "skip blocks", skip, "trainable",
              sum(p.numel() for p in m.parameters() if p.requires_grad))
    first_update = step + 1
    for epoch in range(start_epoch, a.epochs):
        blocks = 0
        done = skip if epoch == start_epoch else 0
        for z, total, valid_count, segment, reference in batches(epoch):
            if not blocks:
                step += 1
                opt.zero_grad(set_to_none=True)
                if scaled:
                    scale_sums = torch.zeros(5, device="cuda")
                logging = (step == first_update or step % a.log_every == 0 or step == a.max_steps
                           or (observed and (step % 100 == 0 or step == first_update)))
                if logging:
                    fsq_stats = torch.zeros(3, device="cuda")
                    hist = torch.zeros(8192, device="cuda")
                    sums = torch.zeros(8, device="cuda")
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
            if a.residual64:
                # 10% each for 1..32 powers of two, 25% full, 15% uniform.
                u = torch.randint(20, z.shape[:-2], device="cuda")
                keep = torch.where(u < 17, 1 << (u // 2).clamp_max(6),
                                   torch.randint(1, 65, u.shape, device="cuda"))
            elif a.prefix_mix:
                keep = torch.randint(1, 33, z.shape[:-2], device="cuda")
                keep.masked_fill_(torch.rand_like(keep, dtype=torch.float32) < 0.25, 32)
            else:
                keep = rates[torch.randint(len(a.rates), z.shape[:-2], device="cuda")]
            t = torch.rand(z.shape[:-2], device="cuda")
            eps = torch.randn_like(z)
            deterministic = None
            if causal:
                special = torch.rand_like(t) < (0.5 if a.residual64 else 0.25)
                if a.schedule == "zero":
                    t = t.masked_fill(special, 0.)
                elif a.schedule == "det":
                    deterministic = special
            if a.monitor_fsq and logging:
                hook = m.encoder.fsq.register_forward_pre_hook(capture_fsq)
            with nullcontext() if sync else ddp.no_sync():
                if a.dual_history:
                    loss, ids = dual_loss(ddp, codec, mel, z, keep, t, eps, segment,
                                          reference, valid_count, a.mel_weight, window)
                    loss = loss * world / capacity
                else:
                    with torch.autocast("cuda", torch.bfloat16):
                        if causal:
                            result = ddp(z, keep, t, eps, segment, deterministic, endpoint=bool(mel), decoder_only_mel=a.decoder_only_mel)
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
                        mel_term = a.mel_weight * spectral
                        if a.flow_mel_weight is not None:
                            weights = torch.where(deterministic, a.mel_weight, a.flow_mel_weight)
                            mel_term = (per_block * valid_count * weights).sum() * world / capacity
                        loss = loss + mel_term
                    if a.adaptive_det or a.det_weight != 1:
                        det_loss = (err * valid_count * deterministic).sum() * world / capacity
                        if a.adaptive_det and step % 100 == 0 and blocks == capacity:
                            other = loss - det_loss
                            norms = torch.stack([encoder_norm(det_loss), encoder_norm(other)])
                            ema = norms if ema is None else ema * .9 + norms * .1
                            det_weight = float((ema[1] / ema[0].clamp_min(1e-9)).clamp(1, 8))
                        loss = loss + (det_weight - 1) * det_loss
                if observed:
                    accumulate_observed(window, keep, valid_count, segment, deterministic, err, per_block)
                if scaled:
                    aux, moments, scale = result[3:]
                    aux_sum = (aux * valid_count).sum()
                    if a.residual_scale == "predict":
                        loss = loss + aux_sum * world / capacity
                    scale_sums[:2] += (moments * valid_count[...,None]).sum((0,1))
                    scale_sums[2] += aux_sum.detach()
                    scale_sums[3] += (scale * valid_count).sum()
                    scale_sums[4] += valid_count.sum()
                loss.backward()
            if a.monitor_fsq and logging:
                hook.remove()
                raw = fsq_inputs.pop().reshape(*keep.shape, slots, 5).float()
                mask = valid_count[..., None] & (torch.arange(slots, device="cuda") < keep[..., None])
                values = raw[mask]
                fsq_stats += torch.stack([values.square().sum(), (values.abs() > 4).sum().float(),
                                         (1 - values.tanh().square()).sum()])

            if logging:
                with torch.no_grad():
                    if not a.dual_history:
                        sums[0] += flow_loss * capacity / world
                        if mel:
                            sums[7] += mel_term.detach() * capacity / world
                            sums[1] += spectral.detach() * capacity / world
                        if a.reset_prob:
                            sums[2] += ((segment[:, 1:] != segment[:, :-1]) & valid_count[:, 1:]).sum()
                        if deterministic is not None:
                            sums[3] += (err * valid_count * ~deterministic).sum()
                            sums[4] += (err * valid_count * deterministic).sum()
                            sums[5] += (valid_count & deterministic).sum()
                    ids, keep = (ids[valid_count], keep[valid_count]) if causal else (ids[:valid_count], keep[:valid_count])
                    valid = ids[torch.arange(slots,device="cuda")[None] < keep[:,None]]
                    hist.scatter_add_(0,valid,torch.ones_like(valid,dtype=torch.float))
            if not sync:
                continue
            if blocks != capacity:
                torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None],capacity/blocks)
            if step == 1:
                for name, param in m.named_parameters():
                    if name in ("encoder.inp.weight", "flow.code.weight", "flow.id_embedding.weight"):
                        print("gradient", name, param.grad.norm().item())
            if a.monitor_fsq and logging:
                dist.all_reduce(fsq_stats)
            if a.dual_history:
                if a.flow_only_from:
                    if step == first_update:
                        assert all(p.grad is None for group in groups[:2] for p in group)
                        assert all(p.grad is not None for p in flow_params)
                    norms = torch.zeros(3, device="cuda")
                    norms[2] = torch.nn.utils.clip_grad_norm_(flow_params, 1., error_if_nonfinite=True)
                else:
                    norms = torch.stack([torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                                         for params in groups])
                norm = norms.norm()
                branch_norms = (norms[0], norms[1:].norm())
                clip_count += (norms > 1)
            else:
                if a.monitor_fsq and logging:
                    branch_norms = torch.stack([grad_norm(enc), grad_norm(decoder)])
                if a.residual_scale == "predict":
                    torch.nn.utils.clip_grad_norm_(m.scale_head.parameters(), 1., error_if_nonfinite=True)
                    norm = torch.nn.utils.clip_grad_norm_(
                        [p for name,p in m.named_parameters() if not name.startswith("scale_head.")],
                        1., error_if_nonfinite=True)
                else:
                    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                if a.monitor_fsq:
                    clip_count += (norm > 1)
            if a.monitor_fsq:
                clip_steps += 1
            if scaled:
                if world > 1:
                    dist.all_reduce(scale_sums)
                scale_sums /= scale_sums[4].clone().clamp_min(1)
                if a.residual_scale == "ema":
                    m.scale_moments.lerp_(scale_sums[:2], .01)
            opt.step()
            used, blocks = blocks, 0
            if logging:
                dist.all_reduce(hist)
                if not a.dual_history:
                    dist.all_reduce(sums)
                metrics = {
                    "step":step, "train/epoch":progress, "train/lr":lr,
                    "train/update_blocks":used, "train/regression_mse":sums[0].item()/used,
                    "train/grad_norm":norm.item(), "train/active_ids":(hist>0).sum().item(),
                    "train/blocks_s":seen/(time.monotonic()-tic),
                }
                if observed and (step == first_update or step % 100 == 0 or step == a.max_steps
                                 or (cache_complete and done == n)):
                    dist.all_reduce(window)
                    if not rank:
                        metrics["prefix"] = by_prefix(window.cpu())
                        metrics["prefix_source"] = "observed"
                    window.zero_()
                if a.dual_history:
                    if a.overfit_ref_clock:
                        metrics["schedule/epoch"] = progress
                        metrics["train/epoch"] = ((epoch-start_epoch)*n + done - skip)/count
                    metrics.pop("train/regression_mse")
                    reduced = window.clone()
                    dist.all_reduce(reduced)
                    metrics.update(summarize(reduced, a.mel_weight))
                    for name, value, clipped in zip(("encoder","direct","flow"), norms, clip_count):
                        metrics[f"grad/{name}"] = value.item()
                        metrics[f"clip/{name}"] = clipped.item() / clip_steps
                    if step == first_update or step % 100 == 0 or (done == n and cache_complete):
                        if not rank:
                            metrics["prefix"] = by_prefix(reduced.cpu())
                        window.zero_()
                else:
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
                    metrics["train/loss"] = metrics["train/regression_mse"] + sums[7].item() / used
                if a.monitor_fsq:
                    probs = hist / hist.sum().clamp_min(1)
                    rms2, saturated, slope = (fsq_stats / (5 * hist.sum().clamp_min(1))).tolist()
                    metrics.update({"train/fsq_input_rms": math.sqrt(rms2),
                                    "train/fsq_saturation_ratio": saturated,
                                    "train/fsq_mean_slope": slope,
                                    "train/fsq_entropy_bits": -(probs * probs.clamp_min(1e-12).log2()).sum().item(),
                                    "train/encoder_grad_norm": branch_norms[0].item(),
                                    "train/decoder_grad_norm": branch_norms[1].item(),
                                    "train/clip_ratio": clip_count.mean().item() / clip_steps})
                    clip_count.zero_()
                    clip_steps = 0
                if deterministic is not None and not a.dual_history:
                    metrics["train/det_weight"] = det_weight
                    metrics["train/unweighted_loss"] = metrics["train/loss"]
                    metrics["train/loss"] += (det_weight - 1) * sums[4].item() / used
                if scaled:
                    metrics["scale/used"] = scale_sums[3].item()
                    metrics["scale/observed_std"] = (scale_sums[1]-scale_sums[0].square()).clamp_min(0).sqrt().item()
                    metrics["scale/log_mse"] = scale_sums[2].item()
                    metrics["train/main_loss"] = metrics["train/loss"]
                    if a.residual_scale == "predict":
                        metrics["train/loss"] += metrics["scale/log_mse"]
                if not rank and a.monitor_gpu:
                    metrics.update(monitor.metrics())
                if step == 1 or step % 1000 == 0:
                    if demo is not None and not rank:
                        if a.dual_history:
                            metrics.update(evaluate(m, codec, mel, *demo, a.rates))
                        else:
                            metrics.update(probe(m, codec, *demo, rates=a.rates))
                if (scaled or a.large120) and not rank and a.sweep_refs and (step == 1 or step % 1000 == 0):
                    from audio_scale_eval import compare
                    metrics.update(compare(m, codec, mel, Path(a.sweep_refs), root, step))
                if not rank and a.sweep_refs and step % 10000 == 0:
                    from sweep_audio_history import sweep
                    if a.dual_history:
                        import soundfile as sf
                        waves = [sf.read(Path(a.sweep_refs) / f"{j}-ref.wav",dtype="float32")[0] for j in (1,2,3)]
                        audio = torch.stack([torch.from_numpy(w) for w in waves]).cuda()
                        lat = codec.stats.normalize(codec.encode(audio)[0])
                        scores = evaluate(m, codec, mel, lat, audio, a.rates, root, step)
                        metrics.update({"eval_"+k:v for k,v in scores.items()})
                    else:
                        metrics.update(sweep(m, codec, mel, a.sweep_refs, root, step))
                    if a.residual64:
                        score = metrics["eval_mel/context_flow8_64" if a.dual_history else "sweep_mel/64"]
                        if score < best_mel:
                            best_mel = score
                            save()
                            link = root / "best.tmp"
                            os.link(root / "latest.pt", link)
                            link.replace(root / "best-flow64.pt")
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
