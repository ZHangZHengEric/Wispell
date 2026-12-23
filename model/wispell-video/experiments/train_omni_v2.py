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
from omni_metric_keys import metric_key
from wispell_video.audio_dit import reconstruction_flow, sample_reconstruction
from wispell_video.omni_v2 import Config, OmniV2


KINDS = ("image", "silent", "av", "music")
NAMES = ("flow", "picture", "audio", "visual_codec", "audio_codec")


class Scores:
    def __init__(self, device):
        # MSE sum, count and reference energy. No averaging of logarithms.
        self.values = torch.zeros(4, 4, 3, device=device, dtype=torch.float64)
        self.audio_stats = {}

    @torch.no_grad()
    def add(self, kind, pred, target, direct=False, valid=None, source=None):
        audio = valid is not None
        if audio:
            pred, target = pred[valid], target[valid]
            # Join spans of the same source within this sequence. Keep only
            # sufficient statistics, not the waveforms or their autograd graphs.
            x, y = target.double(), pred.double()
            stats = torch.stack((x.new_tensor(x.numel()), x.sum(), y.sum(),
                                 x.square().sum(), y.square().sum(), (x * y).sum()))
            key = (KINDS.index(kind), int(direct), source)
            self.audio_stats[key] = self.audio_stats.get(key, 0) + stats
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
                    out[metric_key(f"{prefix}/{kind}/{label}")] = 10 * math.log10(
                        max(signal, 1e-15) / max(err, 1e-15)
                    )
        out.update(self.audio_metrics(prefix, sync))
        return out

    @torch.no_grad()
    def audio_metrics(self, prefix, sync):
        # RMS is sample weighted. SI-SNR is the mean of zero-mean, per-source
        # dB scores. A constant signal has no defined projection direction.
        totals = self.values.new_zeros(len(KINDS), 2, 5)
        for (kind, direct, _), stats in self.audio_stats.items():
            n, sx, sy, xx, yy, xy = stats.unbind()
            count = n.clamp_min(1)
            ref = (xx - sx.square() / count).clamp_min(0)
            est = (yy - sy.square() / count).clamp_min(0)
            cross = xy - sx * sy / count
            usable = (ref > 1e-12) & (est > 1e-12)
            proj = cross.square() / ref.clamp_min(1e-12)
            residual = (est - proj).clamp_min(0)
            floor = est.clamp_min(1e-12) * 1e-12
            db = 10 * torch.log10((proj + floor) / (residual + floor))
            totals[kind, direct] += torch.stack((n, xx, yy, db * usable, usable.double()))
        if sync:
            totals = data.reduce_sum(totals)
        out = {}
        for kind, paths in zip(KINDS, totals.tolist()):
            for direct, (n, xx, yy, db, count) in enumerate(paths):
                if not n:
                    continue
                path = "codec_audio" if direct else "audio"
                key = metric_key(f"{prefix}/{kind}/{path}")
                if xx > 0:
                    out[key + "_rms_ratio"] = math.sqrt(yy / xx)
                if count:
                    out[key + "_si_snr"] = db / count
        return out


def gradient_groups(net):
    visual = tuple(net.visual.parameters())
    audio = tuple(net.audio.parameters())
    ids = {id(p) for p in visual + audio}
    main = tuple(p for p in net.parameters() if id(p) not in ids)
    return main, visual, audio


def clip_groups(net):
    groups = {
        "dit": tuple(net.dit.parameters()),
        "compress": tuple(net.reader.parameters()),
        "sound": tuple(net.sound.parameters()),
        "visual_codec": tuple(net.visual.parameters()),
        "audio_codec": tuple(net.audio.parameters()),
    }
    used = {id(p) for ps in groups.values() for p in ps}
    # Remaining parameters are the joint projection, modality norms and refinement.
    assert net.lm is None
    groups["fusion"] = tuple(p for p in net.parameters() if id(p) not in used)
    assert sum(map(len, groups.values())) == len(list(net.parameters()))
    return groups


def clip_modules(groups, logs, device):
    norms = torch.stack([
        torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True).to(device)
        for ps in groups.values()
    ])
    for key, val in zip(groups, norms.tolist()):
        logs[f"train/{key}_grad_norm"] = val
    return norms.norm()


def backward_terms(terms, world, routes, condition=None):
    if routes is None:
        (torch.stack(terms).sum() * world).backward()
        return
    main, visual, audio = routes
    # Direct and main paths share encoder activations. Restrict leaf gradients,
    # preserving the decoder Jacobians with respect to the generated grids.
    for loss, params in zip(terms[3:], (visual, audio), strict=True):
        if loss.requires_grad:
            torch.autograd.backward(loss * world, inputs=params, retain_graph=True)
    main_loss = sum(terms[:3]) * world
    if condition is None:
        torch.autograd.backward(main_loss, inputs=main)
    else:
        code, grad = condition
        outputs, grads = [code], [grad]
        if main_loss.requires_grad:
            outputs.append(main_loss)
            grads.append(None)
        torch.autograd.backward(outputs, grads, inputs=main)


def stratified_times(n, samples, device, uniform_prob=0.0):
    """Stratify component quantiles. Both components have median 0.5."""
    u = (torch.arange(samples, device=device)[:, None]
         + torch.rand(samples, n, device=device)) / samples
    order = torch.rand_like(u).argsort(dim=0)
    u = u.gather(0, order).clamp(1e-7, 1-1e-7)
    t = torch.special.ndtri(u).sigmoid()
    if uniform_prob:
        # Independent mixture choices. With two draws each block gets
        # one sample on each side of 0.5, including mixed-component pairs.
        t = torch.where(torch.rand_like(u) < uniform_prob, u, t)
    return t


def latent_flow(dit, code, z, history, times, noise):
    # Prepare chronological positions and masks BEFORE replicating the queries.
    # All replicas share the same real prefix and cannot see one another.
    k, n = times.shape
    goal = z.detach().float()
    sem, space, time, whole, memory = dit.prepare(code, goal.shape, history, goal)
    def repeat(x):
        if isinstance(x, tuple):
            return tuple(repeat(part) for part in x)
        return x.repeat(k, *([1] * (x.ndim - 1)))
    if memory is not None:
        values, phase, mask = memory
        memory = (values, phase, repeat(mask))
    sem = sem.repeat(1, k, 1) if sem.ndim == 3 else repeat(sem)
    ctx = (sem, repeat(space), repeat(time) if time is not None else None,
           repeat(whole), memory)
    u = times.reshape(k, n, 1, 1, 1, 1)
    state = torch.lerp(noise, goal[None], u)
    v = dit(state.flatten(0, 1), times.flatten(), ctx).reshape_as(state)
    loss = F.mse_loss(v, goal[None] - noise)
    with torch.no_grad():
        end = state + (1 - u) * v
        err = (end - goal[None]).square().mean()
    return loss, end[0], err


def backward_latent(dit, code, z, history, times, noise, weight):
    """Accumulate DiT grads per draw, passing summed condition grads back once."""
    # Independent codecs never receive flow gradients via goal or history.
    refs = [r.detach() for r in history]
    leaf = code.detach().requires_grad_(True)
    total = code.new_zeros((), dtype=torch.float32)
    error = torch.zeros_like(total)
    first = None
    for t, e in zip(times.split(1), noise.split(1), strict=True):
        # Do not reuse a previous backward's autocast weight graph.
        with torch.autocast(code.device.type, dtype=torch.bfloat16,
                            enabled=code.is_cuda, cache_enabled=False):
            loss, end, err = latent_flow(dit, leaf, z, refs, t, e)
        with torch.autocast(code.device.type, enabled=False):
            (loss * (weight / len(times))).backward()
        if first is None:
            first = end
        total += loss.detach() / len(times)
        error += err / len(times)
    return total, first, error, leaf.grad


def objective(net, lp, pack, idx, a, world, device, routes=None):
    items, counts, cpu = pack
    spans = data.stage_inputs(cpu, device)
    chosen, sc = data.direct_spans(
        items, data.shared_codec_positions(idx * a.length, a.length, a.seed)
    )
    counts = counts + [sum(sc[:3]), sc[4]]
    if world > 1:
        counts = data.reduce_sum(torch.tensor(counts, device=device)).tolist()
    latent = a.latent_samples
    nvis = max(sum(counts[:2]), 1)
    totals = torch.zeros(len(NAMES), device=device)
    zero_count = totals.new_zeros(())
    scores = Scores(device)
    audio_fm = net.config.audio_dit
    # Every rank must enter the same score reductions, even on silent packs.
    step = idx // world + 1
    sample_scores = Scores(device) if audio_fm and (
        step == 1 or (a.eval_every and step % a.eval_every == 0)
    ) else None
    normalized = net.config.normalized_reconstruction
    power = totals.new_zeros((2, 2))
    grid_error = totals.new_zeros(())
    # Raw history is replayed through the live encoder. Do not keep stale
    # detached memory or retain every DiT backward graph across spans.
    history = {}
    seen = 0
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
        code_grad = None
        terms = [totals.new_zeros(()) for _ in NAMES]
        with torch.autocast("cuda", torch.bfloat16):
            code, z, az, raw_z, raw_az = net.encode(
                pixels, wav, valid, return_native=True
            )
            if z is not None:
                refs_z = [
                    net.visual_grid(r[:, None].movedim(-1, 2).float() / 255.0)
                    for r in refs
                ]
                for prior, _, _ in past:
                    refs_z.append(net.visual_grid(prior))
                if latent:
                    t = stratified_times(n, latent, device, a.uniform_prob)
                    noise = torch.randn((latent, *z.shape), device=device, dtype=torch.float32)
                    if kind == "video" and latent > 1:
                        fm, estimate, grid_mse, code_grad = backward_latent(
                            net.dit, code, z, refs_z, t, noise, world * n / nvis
                        )
                    else:
                        fm, estimate, grid_mse = latent_flow(net.dit, code, z, refs_z, t, noise)
                else:
                    t = net.sample_time(z, a.one_jump)
                    zero_count += (t == 0).sum()
                    fm, estimate = net.flow(code, z, refs_z, t=t, one_jump=a.one_jump)
                    grid_mse = fm.detach()
                if normalized:
                    power[0, 0] += z.detach().square().sum()
                    power[0, 1] += z.numel()
                    grid_error += grid_mse * z.numel()
                terms[0] = fm * n / nvis
                # One randomly ordered draw per position for metrics only.
                with torch.set_grad_enabled(not latent), torch.autocast(
                    "cuda", torch.bfloat16, cache_enabled=False
                ):
                    pred = net.decode(estimate, pixels.shape[-2:])
                selection = list(take)
                if selection:
                    # Bypass both normalization and its inverse for direct losses.
                    if net.config.native_codec:
                        direct = net.visual.decode(raw_z[selection].float(), pixels.shape[-2:])
                    else:
                        direct = net.decode(z[selection], pixels.shape[-2:])
            if az is not None:
                old = [(w, m) for _, w, m in past if w is not None]
                oldz = (
                    net.audio_grid(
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
                if normalized:
                    # Exclude missing and partially padded 125-sample slots.
                    full = valid.reshape(-1, 32, 125).all(-1)
                    power[1, 0] += (az.detach().square().sum(-1) * full).sum()
                    power[1, 1] += full.sum() * az.size(-1)
                if audio_fm:
                    audio_t = stratified_times(n, latent, device, a.uniform_prob)
                    eps = torch.randn((latent, *az.shape), device=device)
                    terms[2], out = reconstruction_flow(
                        net.sound, code, az, oldz, valid, slots, audio_t, eps, counts[3]
                    )
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                        audio = net.decode_audio(out).reshape_as(wav).float()
                        if sample_scores is not None:
                            sampled = sample_reconstruction(net.sound, code, az, oldz, slots, eps[0])
                            sample_scores.add("av" if kind == "video" else "music",
                                              net.decode_audio(sampled).reshape_as(wav).float(),
                                              wav, valid=valid, source=id(row))
                else:
                    out = net.sound(code, az, oldz, slots[:-1])
                    audio = net.decode_audio(out).reshape_as(wav).float()
                audio_ix = list(take)
                if audio_ix:
                    direct_audio = raw_az if net.config.native_codec else az
                    ad = net.audio.decode(direct_audio[audio_ix]).float()
        if kind != "image":
            history[id(row), start + n] = past + [(pixels, wav, valid)]
        if z is not None:
            if not latent:
                y, gt = pred.flatten(0, 1).float(), pixels.flatten(0, 1)
                picture = (data.image_picture_objective(y, gt, lp)[0]
                           if kind == "image" else data.video_picture(y, gt, lp))
                terms[1] = picture * n / nvis
            if selection:
                target = pixels[selection]
                weight = len(selection) / max(counts[8], 1)
                terms[3] = F.mse_loss(direct.float(), target) * weight
                if latent:
                    # Never difference non-adjacent sparse samples.
                    if kind == "image":
                        extra = data.image_picture_objective(direct[:, 0].float(), target[:, 0], lp)[0]
                    else:
                        extra = torch.stack([data.video_picture(y.float(), gt, lp)
                                             for y, gt in zip(direct, target, strict=True)]).mean()
                    terms[3] = terms[3] + extra * weight
            labels = (
                ["image"] * n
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
            scores.add(name, audio, wav, valid=valid, source=id(row))
            if not audio_fm:
                terms[2] = data.audio_terms(audio, wav, valid, counts)
            if audio_ix:
                target = wav.reshape(n, -1)[audio_ix]
                keep = valid.reshape(n, -1)[audio_ix]
                scores.add(name, ad, target, True, keep, source=id(row))
                terms[4] = (ad - target).abs().masked_select(keep).sum() / max(
                    counts[9], 1
                )
        backward_terms(terms, world, routes, None if code_grad is None else (code, code_grad))
        totals += torch.stack([v.detach() for v in terms])
        seen += n
    assert seen == a.length
    # Reuse the training endpoint at the sampled time. Codec uses only direct spans.
    logs = scores.finish("train_eval", True)
    if normalized:
        power = data.reduce_sum(power)
        error = data.reduce_sum(grid_error)
        levels = (power[:, 0] / power[:, 1].clamp_min(1)).sqrt()
        for i, name in enumerate(("visual", "audio")):
            if power[i, 1].item():
                logs[f"train/{name}_grid_rms"] = levels[i].item()
                logs[f"train/{name}_scale"] = net.latent_power[i].sqrt().item()
        if power[0, 0].item() > 0:
            logs["train/grid_relative_mse"] = (error / power[0, 0]).item()
        net.update_power(power)
    if a.one_jump:
        logs["train/visual_t_zero_fraction"] = float(data.reduce_sum(zero_count)) / nvis
    logs.update(
        {
            "train/" + name: value
            for name, value in zip(NAMES, data.reduce_sum(totals).tolist())
        }
    )
    logs["train/loss"] = sum(logs["train/" + k] for k in NAMES)
    if audio_fm:
        logs["train/audio_velocity_mse"] = logs.pop("train/audio")
        for key in list(logs):
            if key.endswith(("/audio_snr", "/audio_si_snr", "/audio_rms_ratio")):
                logs[key.replace("/audio_", "/interpolated_audio_")] = logs.pop(key)
        if sample_scores is not None:
            for key, value in sample_scores.finish("train_eval", True).items():
                logs[key.replace("/audio_", "/sample8_audio_")] = value
    if latent:
        logs.pop("train/picture")
        logs["train/velocity_mse"] = logs.pop("train/flow")
        logs["train/flow_samples"] = latent * sum(counts[:2])
        for key in list(logs):
            if key.endswith("/dit_psnr"):
                logs[key.replace("/dit_psnr", "/interpolated_psnr")] = logs.pop(key)
    elif normalized:
        logs["train/endpoint_mse"] = logs.pop("train/flow")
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
    if not 0 <= a.uniform_prob <= 1 or (a.uniform_prob and not a.latent_samples):
        raise ValueError("--uniform-prob must be in [0,1] and requires latent FM")
    if a.latent_samples < 0 or (a.latent_samples and (
        a.one_jump or not (a.independent_codecs and a.native_codec and a.normalized_reconstruction)
    )):
        raise ValueError("Latent FM needs independent native codecs, normalization and no jump")
    if not a.latent_samples and a.normalized_reconstruction and not (a.independent_codecs and a.one_jump):
        raise ValueError("Normalized reconstruction requires one-jump and independent codecs")
    if a.audio_dit is None:
        if a.resume:
            saved = torch.load(Path(a.out) / "checkpoint.pt", map_location="cpu",
                               mmap=True, weights_only=True)
            a.audio_dit = saved["config"]["model"].get("audio_dit", False)
            del saved
        else:
            a.audio_dit = bool(a.latent_samples and a.paired_audio)
    if a.audio_dit and not (a.paired_audio and a.latent_samples):
        raise ValueError("Audio DiT requires paired audio and latent FM")
    net = OmniV2(Config(audio_dit=a.audio_dit, audio_slots=a.audio_slots, paired_audio=a.paired_audio,
                        normalized_reconstruction=a.normalized_reconstruction,
                        native_codec=a.native_codec,
                        layerwise_condition=a.layerwise_condition)).to(device)
    clipping = clip_groups(net) if a.normalized_reconstruction else None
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
    if not a.audio_dit:
        cfg.pop("audio_dit")
        cfg["model"].pop("audio_dit")
    if not a.uniform_prob:
        cfg.pop("uniform_prob")
    if not a.latent_samples:
        cfg.pop("latent_samples")
    if not a.layerwise_condition:
        cfg.pop("layerwise_condition")
        cfg["model"].pop("layerwise_condition")
    if not a.native_codec:
        cfg.pop("native_codec")
        cfg["model"].pop("native_codec")
    if not a.normalized_reconstruction:
        cfg.pop("normalized_reconstruction")
        cfg["model"].pop("normalized_reconstruction")
    if not a.independent_codecs:
        cfg.pop("independent_codecs")
    if not a.paired_audio:
        cfg.pop("paired_audio")
        cfg.pop("audio_codec_lr")
        cfg["model"].pop("paired_audio")
    if not a.audio_slots:
        cfg.pop("audio_slots")
        cfg["model"].pop("audio_slots")
    if not a.one_jump:
        cfg.pop("one_jump")  # preserve standard V2 checkpoint compatibility
    if rank == 0:
        print(json.dumps(cfg), flush=True)
    params = list(net.parameters())
    codec = list(net.visual.parameters())
    if a.paired_audio:
        audio = [*net.sound.parameters(), *net.fuse.parameters()]
        separate = [list(net.audio.parameters())]
    else:
        audio = [*net.audio.parameters(), *net.sound.parameters()]
        separate = []
    special = [codec, audio, *separate]
    ids = {id(p) for group in special for p in group}
    main = [p for p in params if id(p) not in ids]
    groups = [main, *special]
    rates = [a.lr, a.codec_lr, a.audio_lr]
    if a.paired_audio:
        rates.append(a.audio_codec_lr)
    assert sum(map(len, groups)) == len(params)
    opt = torch.optim.AdamW([{"params": ps} for ps in groups], fused=True)
    routes = gradient_groups(net) if a.independent_codecs else None
    transition = None
    step = 0
    path = Path(a.out)
    path.mkdir(exist_ok=True, parents=True)
    ck = path / "checkpoint.pt"
    if a.resume:
        state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
        previous = dict(state["config"])
        if routes and "independent_codecs" not in previous:
            previous["independent_codecs"] = True
            transition = state["step"] + 1
        if cfg != previous:
            raise ValueError("Run configuration changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if transition is not None:
            # Do not carry indirect loss momentum into the two direct branches.
            for param in routes[1] + routes[2]:
                opt.state.pop(param, None)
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
            for group, rate in zip(opt.param_groups, rates, strict=True):
                group["lr"] = rate * factor
            opt.zero_grad(set_to_none=True)
            logs = objective(net, metric, pack, idx, a, world, device, routes)
            data.sync_gradients(params, device)
            if clipping:
                norm = clip_modules(clipping, logs, device)
                logs["train/independent_codecs"] = 1
            elif routes:
                norms = torch.stack([
                    torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True).to(device)
                    for ps in routes
                ])
                norm = norms.norm()
                logs["train/independent_codecs"] = 1
                for key, val in zip(("main", "visual_codec", "audio_codec"), norms.tolist()):
                    logs[f"train/{key}_grad_norm"] = val
            else:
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
                        logs["train/audit/" + k + "_grad"] = torch.stack(grads).norm().item()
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
                if a.paired_audio:
                    probes.update(audio_compress=net.sound.compress.weight,
                                  audio_expand=net.sound.out.weight)
                if a.audio_dit:
                    probes.update(audio_flow=net.sound.flow.input_proj.weight,
                                  audio_flow_end=net.sound.flow.layers[-1].condition.weight)
                if a.audio_slots:
                    probes.update(audio_join=net.sound.join.weight, audio_local=net.sound.local.weight)
                before = {
                    k: p.detach().clone()
                    for k, p in probes.items()
                    if p.grad is not None
                }
            opt.step()
            if step == 1:
                for key, old in before.items():
                    logs[f"train/audit/{key}_delta"] = (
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
            if a.paired_audio:
                logs["train/audio_codec_lr"] = a.audio_codec_lr * factor
            if step in (8, 32, transition) or step % a.eval_every == 0 or step == stop:
                if rank == 0:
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
        eval_every=64,  # Also measure 8-step audio sampling on this training pack.
        eval_steps=2,  # Kept for compatibility with saved run configurations.
        stop_after=0,
        lr=0.0001,
        codec_lr=0.00003,
        audio_lr=0.0005,
        audio_codec_lr=0.0005,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument(
        "--one-jump",
        action="store_true",
        help="25%% pure noise, otherwise a detached Euler step from 0 to t",
    )
    p.add_argument("--audio-dit", action=argparse.BooleanOptionalAction, default=None,
                   help="Enabled for new paired latent FM runs. Resumes inherit the checkpoint.")
    p.add_argument("--paired-audio", action="store_true")
    p.add_argument("--audio-slots", action="store_true")
    p.add_argument("--normalized-reconstruction", action="store_true")
    p.add_argument("--independent-codecs", action="store_true")
    p.add_argument("--native-codec", action="store_true")
    p.add_argument("--layerwise-condition", action="store_true",
                   help="Project the complete semantic condition independently for each DiT block")
    p.add_argument("--latent-samples", type=int, default=0,
                   help="Stratified time draws per visual block for latent-only FM")
    p.add_argument("--uniform-prob", type=float, default=0.0,
                   help="Uniform component probability in the logit-normal time mixture")
    p.add_argument("--resume", action="store_true")
    launch(p.parse_args())
