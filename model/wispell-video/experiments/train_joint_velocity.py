"""Four-frame observed-block reconstruction from scratch: train the codec, condition and DiT."""

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from lpips import LPIPS
from wispell_video.picture_loss import (
    LPIPS_WEIGHT,
    MS_STTD_SCALES,
    ms_sttd_chunk,
    ms_sttd_seam,
    joint_picture_loss,
)

import train_full_picture as base
from head_factorial_models import DiTField, RawConditionReadout
from region_codec import Encoder, SHAPE
from wispell_video.reconstruction import OverlapRepair
from wispell_video.motion_decoder import GridDetailDecoder
from train_velocity_picture import Utilization, atomic_save


class Videos:
    read = base.Source.read

    def __init__(self, manifest):
        self.folder = manifest.parent
        self.rows = json.loads(manifest.read_text())["train"]


def rgb(x):
    return x.permute(0, 1, 4, 2, 3).flatten(0, 1).float().div_(255)


def patch_means(old):
    result = []
    for x in old.split(4):
        frames = rgb(x).sub_(0.5)
        h, w = frames.shape[-2:]
        frames = F.pad(frames, (0, -w % 16, 0, -h % 16), mode="replicate")
        result.append(
            F.adaptive_avg_pool2d(F.pixel_unshuffle(frames, 16), (6, 8))
            .permute(0, 2, 3, 1)
            .reshape(-1, 4, 6, 8, 768)
            .permute(0, 2, 3, 1, 4)
            .bfloat16()
        )
    return torch.cat(result)


class Condition(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(32)
        self.norm = nn.LayerNorm(2048)

    def forward(self, previous, current):
        # Box selection depends only on the observed RGB. All convolutions below learn.
        with torch.no_grad():
            b, _, h, w, _ = current.shape
            delta = (current.float() - previous[:, -1:].float()).mean(-1)
            activity = (
                (current.float() - previous[:, -1:].float()).abs().mean(-1).amax(1)
            )
            activity = F.avg_pool2d((activity - 4).clamp_min_(0).pow_(1.5)[:, None], 8)[
                :, 0
            ]
            cut = (
                torch.quantile(activity.flatten(1), 0.99, dim=1)[:, None, None] * 0.028
            )
            mass = activity * (activity > cut.clamp_min(2))

            def bounds(m, limit):
                s = m.cumsum(1)
                ends = torch.searchsorted(
                    s.contiguous(),
                    (s[:, -1:] * s.new_tensor([0.006, 0.994])).contiguous(),
                )
                empty = s[:, -1] < 3
                low = torch.where(empty, 0, ((ends[:, 0] - 2) * 8).clamp_min(0))
                high = torch.where(
                    empty, limit, ((ends[:, 1] + 3) * 8).clamp_max(limit)
                )
                return low, high

            x0, x1 = bounds(mass.sum(1), w)
            y0, y1 = bounds(mass.sum(2), h)
            box = torch.stack((x0 / w, y0 / h, x1 / w, y1 / h), 1)
            x = (torch.arange(SHAPE[1], device=box.device) + 0.5) / SHAPE[1]
            y = (torch.arange(SHAPE[0], device=box.device) + 0.5) / SHAPE[0]
            xx = (
                box[:, 0, None, None]
                + (box[:, 2] - box[:, 0])[:, None, None] * x[None, None, :]
            )
            yy = (
                box[:, 1, None, None]
                + (box[:, 3] - box[:, 1])[:, None, None] * y[None, :, None]
            )
            coords = torch.stack(torch.broadcast_tensors(xx, yy), -1) * 2 - 1
            inputs = (
                torch.cat((previous, current), 1)
                .permute(0, 1, 4, 2, 3)
                .reshape(b, 24, h, w)
                .float()
                / 255
            )
            crop = F.grid_sample(
                inputs,
                coords,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            xs = torch.arange(w, device=box.device)[None, None, :]
            ys = torch.arange(h, device=box.device)[None, :, None]
            outside = ~(
                (xs >= x0[:, None, None])
                & (xs < x1[:, None, None])
                & (ys >= y0[:, None, None])
                & (ys < y1[:, None, None])
            )
            offset = (delta * outside[:, None]).sum((-2, -1)) / (
                255 * outside.sum((1, 2)).clamp_min(1)[:, None]
            )
        feature = self.encoder(crop[:, :12], crop[:, 12:]).flatten(1)
        return self.norm(torch.cat((box, offset, feature), 1))


class JointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.train_one_jump = False
        self.noise_std = 0.5
        self.register_buffer("flow_time_counts", torch.zeros(2, dtype=torch.long), persistent=False)
        # Random orthonormal initial projection; analysis and synthesis train independently.
        basis = (
            torch.linalg.qr(torch.randn(768, 256), mode="reduced")
            .Q.T.contiguous()
            .view(256, 3, 16, 16)
        )
        self.analysis = nn.Parameter(basis)
        self.synthesis = nn.Parameter(basis.clone())
        self.decoder = OverlapRepair(256)
        self.decoder.grid_detail = GridDetailDecoder()
        self.condition = Condition()
        self.head = DiTField(3072, readout="direct_velocity", gate_state=True)
        self.head.raw_condition_readout = RawConditionReadout()

    def encode(self, x):
        frames = rgb(x) - 0.5
        h, w = frames.shape[-2:]
        frames = F.pad(frames, (0, -w % 16, 0, -h % 16), mode="replicate")
        z = F.conv2d(frames, self.analysis, stride=16)
        return z.reshape(len(x), x.shape[1] * self.analysis.shape[0], *z.shape[-2:]).permute(0, 2, 3, 1).contiguous()

    def decode(self, z, h, w):
        f = z.permute(0, 3, 1, 2).reshape(-1, 256, *z.shape[1:3])
        rgb0 = F.conv_transpose2d(f, self.synthesis, stride=16).float() + 0.5
        return self.decoder(f, rgb0)[:, :, :h, :w]

    def sample_grid(self, prepared, noise):
        if hasattr(self.head, "sample_endpoint_flow"):
            return self.head.sample_endpoint_flow(prepared, noise)
        mid = noise + 0.5 * self.head(prepared, noise, noise.new_zeros(len(noise)), noise)
        return mid + 0.5 * self.head(prepared, mid, noise.new_full((len(noise),), 0.5), noise)

    def one_jump_loss(self, prepared, noise, uniform_time, target_grid):
        # A single uniform draw gives an atom of mass 1/4 at zero, followed by U(0,1).
        t = ((uniform_time - 0.25) / 0.75).clamp_min(0)
        time = t[:, None, None, None]
        with torch.no_grad():
            zeros = (t == 0).sum()
            self.flow_time_counts[0].add_(zeros)
            self.flow_time_counts[1].add_(t.numel())
            if zeros.item() == t.numel():
                state = noise
            else:
                # No cached no-grad weight casts may leak into the trainable call below.
                with torch.autocast(noise.device.type, enabled=False if noise.device.type == "cpu" else torch.is_autocast_enabled(), dtype=torch.bfloat16, cache_enabled=False):
                    first = self.head(prepared, noise, torch.zeros_like(t), noise)
                state = noise + time * first.float()
        velocity = self.head(prepared, state, t, noise).float()
        remaining = 1 - time
        endpoint = state + remaining * velocity
        # Regress the velocity needed from the actual state. Bound its weight
        # near the endpoint without changing either t or the sampling path.
        error = ((endpoint - target_grid.detach().float()) / remaining.clamp_min(getattr(self, "min_remaining", 1/16))).square()
        return error, endpoint

    def forward(self, previous, current, history_means, start, seed, sample=False, *, block_condition=None):
        b, _, h, w, _ = current.shape
        with base.amp():
            grid = self.encode(current)
            prev = self.encode(previous)
            # The analysis convolution is linear, so averaging raw patches then
            # projecting them keeps the gradient to the current encoder for all history.
            memory = None
            if self.head.memory is not None:
                coarse = F.linear(history_means, self.analysis.flatten(1)).flatten(-2)
                memory = base.history_memories(self.head.memory, coarse, prev, start)
            if block_condition is None:
                block_condition = self.condition(previous, current)
            cond = self.head.prepare(block_condition, [prev], memory=memory)
            noise, times = [], []
            for i in range(b):
                gen = torch.Generator(device=grid.device).manual_seed(seed + i)
                noise.append(
                    torch.randn(
                        grid[i : i + 1].shape, device=grid.device, generator=gen
                    )
                )
                times.append(torch.rand(1, device=grid.device, generator=gen))
            noise = torch.cat(noise) * self.noise_std
            t = torch.cat(times)
            if sample:
                reconstruction = self.decode(grid, h, w)
                final = self.sample_grid(cond, noise)
                return reconstruction.clamp(0, 1), self.decode(final, h, w).clamp(0, 1)
            if hasattr(self.head, "endpoint_loss"):
                error, endpoint = self.head.endpoint_loss(
                    cond, noise, t, grid, self.flow_time_counts, self.train_one_jump
                )
            elif self.train_one_jump:
                error, endpoint = self.one_jump_loss(cond, noise, t, grid)
            else:
                z = torch.lerp(noise, grid.float(), t[:, None, None, None])
                v = self.head(cond, z, t, noise).float()
                error = (v - (grid.detach().float() - noise)).square()
                endpoint = z + (1 - t[:, None, None, None]) * v
            fm = error.mean()
            return fm, self.decode(endpoint, h, w).float()


@torch.inference_mode()
def evaluate(model, src, rank, iteration, out):
    model.eval()
    rec = rank * len(src.rows) // 4
    hand_rec = next(
        i for i, r in enumerate(src.rows) if Path(r["file"]).name.startswith("0013_")
    )
    s = torch.zeros(6, device="cuda", dtype=torch.double)
    for r, start, n, hand in [(rec, 1, 8, False), (hand_rec, 53, 72, True)]:
        raw = src.read(r, start, n)[-(n + 1) :].cuda()
        means = patch_means(raw[:-1])
        indexes = range(rank, n, 4) if hand else range(n)
        for i in indexes:
            cur = raw[i + 1 : i + 2]
            codec, pred = model(
                raw[i : i + 1],
                cur,
                means[:i],
                i,
                700000 + r * 100000 + start + i,
                sample=True,
            )
            gt = rgb(cur)
            if hand:
                c = (codec - gt).square()[:, :, 180:324, 490:634].mean()
                p = (pred - gt).square()[:, :, 180:324, 490:634].mean()
                s[2] += c
                s[3] += p
                if i < 17:
                    s[4] += c
                    s[5] += p
                if i == 0:
                    row = torch.cat(
                        [v[-1, :, 180:324, 490:634] for v in (gt, codec, pred)], 2
                    )
                    img = row.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                    base.cv2.imwrite(str(out / "latest-hand.png"), img[:, :, ::-1])
            else:
                s[0] += (codec - gt).square().mean()
                s[1] += (pred - gt).square().mean()
    dist.all_reduce(s)
    model.train()
    keys = (
        "codec_psnr",
        "two_step_psnr",
        "codec_hand_psnr",
        "hand_psnr",
        "codec_active_hand_psnr",
        "active_hand_psnr",
    )
    return {
        k: -10 * math.log10(max(x / n, 1e-15))
        for k, x, n in zip(keys, s.tolist(), [32, 32, 72, 72, 17, 17], strict=True)
    }


def average_gradients(params):
    """One DDP-equivalent average after all local chunk and boundary derivatives."""
    bucket, size = [], 0

    def flush():
        if not bucket:
            return
        flat = nn.utils.parameters_to_vector(bucket)
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        offset = 0
        for g in bucket:
            g.copy_(flat.narrow(0, offset, g.numel()).view_as(g))
            offset += g.numel()
        bucket.clear()

    for p in params:
        if p.grad is None:
            continue
        g = p.grad
        if size + g.numel() > 8 * 1024**2:
            flush()
            size = 0
        bucket.append(g)
        size += g.numel()
    flush()


def train_span(
    model,
    metric,
    raw,
    history,
    group_size,
    seed,
    edge_count,
    totals,
    *,
    fused_ms_sttd=False,
):
    """Delay one backward so both neighbours learn from each cross-chunk edge."""
    chunk_loss, seam_loss = ms_sttd_chunk, ms_sttd_seam
    if fused_ms_sttd:
        from wispell_video.tail_distortion_cuda import (
            ms_sttd_cuda_chunk,
            ms_sttd_cuda_seam,
        )

        chunk_loss, seam_loss = ms_sttd_cuda_chunk, ms_sttd_cuda_seam
    pending = None
    blocks = len(raw) - 1
    for lo in range(0, blocks, group_size):
        hi = min(lo + group_size, blocks)
        current = raw[lo + 1 : hi + 1]
        fm, prediction = model(raw[lo:hi], current, history[: hi - 1], lo, seed + lo)
        gt = rgb(current)
        residual = prediction.detach() - gt
        incoming = None
        if pending is not None:
            old_fm, old_prediction, old_gradient, old_last = pending
            # The seam only depends on right minus left, so its two RGB
            # derivatives are equal and opposite.
            right = residual[:1].detach().requires_grad_()
            seam = seam_loss(old_last, right, edge_count)
            (incoming,) = torch.autograd.grad(seam, right)
            old_gradient[-1:].sub_(incoming)
            torch.autograd.backward((old_fm, old_prediction), (None, old_gradient))
            totals[1] += seam.detach()
            del pending, old_fm, old_prediction, old_gradient, old_last

        # Form the derivatives at the RGB output one objective at a time.
        # Each objective is evaluated once and releases its activations before
        # the next. The combined RGB derivative backpropagates through the model.
        fraction = (hi - lo) / 128
        residual.requires_grad_()
        sttd = chunk_loss(residual, 512, edge_count)
        (image_gradient,) = torch.autograd.grad(sttd, residual)
        image = prediction.detach().requires_grad_()
        with base.amp():
            lp = metric(image.clamp(0, 1), gt, normalize=True).float().mean()
        (perceptual_gradient,) = torch.autograd.grad(lp, image)
        image_gradient.add_(perceptual_gradient, alpha=LPIPS_WEIGHT * fraction)
        if incoming is not None:
            image_gradient[:1].add_(incoming)
        totals += torch.stack((fm * fraction, sttd, lp * fraction)).detach()
        if hi == blocks:
            torch.autograd.backward((fm * fraction, prediction), (None, image_gradient))
        else:
            pending = (
                fm * fraction,
                prediction,
                image_gradient,
                residual[-1:].detach(),
            )


def split_codec_group(optimizer, model):
    group = optimizer.param_groups[0]
    codec_ids = {id(p) for p in (model.analysis, model.synthesis, *model.decoder.parameters())}
    codec = [p for p in group["params"] if id(p) in codec_ids]
    group["params"] = [p for p in group["params"] if id(p) not in codec_ids]
    optimizer.add_param_group({**group, "params": codec})


def train_codec_block(model, metric, frames, args, totals):
    # The primary graph has already been released. Re-encode just this selected
    # block to bound peak memory on the shared GPU, using its original four frames.
    with base.amp():
        pred = model.decode(model.encode(frames), *frames.shape[2:4]).float()
    gt = rgb(frames)
    chunk_loss = ms_sttd_chunk
    if args.fused_ms_sttd:
        from wispell_video.tail_distortion_cuda import ms_sttd_cuda_chunk
        chunk_loss = ms_sttd_cuda_chunk
    sttd = chunk_loss(pred - gt, 4, 3)
    with base.amp():
        lp = metric(pred.clamp(0, 1), gt, normalize=True).float().mean()
    (joint_picture_loss(sttd, lp) / args.codec_samples).backward()
    totals += torch.stack((sttd, lp)).detach() / args.codec_samples


def main(a):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    base.cv2.setNumThreads(1)
    dist.init_process_group("nccl")
    torch.manual_seed(1981)
    src = Videos(a.manifest)
    packs = base.Packs(src.rows, 128, 1981)
    assert len(src.rows) == 50 and packs.total == 32350 and dist.get_world_size() == 4
    model = JointModel().cuda().train()
    # Each rank starts from the same weights; gradients are reduced once per
    # optimizer update after exact two-sided seam supervision.
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    torch.hub.set_dir(str(a.perceptual_cache))
    metric = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, fused=True)
    out = a.out
    ckpath = out / "checkpoint.pt"
    first, best = 0, float("-inf")
    if ckpath.exists():
        ck = torch.load(ckpath, mmap=True, weights_only=True, map_location="cpu")
        model.load_state_dict(ck["model"])
        # An older run stored one group in original model-parameter order.
        # Bind its moments to the original tensors before splitting that group.
        if len(ck["optimizer"]["param_groups"]) == 1:
            opt.load_state_dict(ck["optimizer"])
        else:
            split_codec_group(opt, model)
            opt.load_state_dict(ck["optimizer"])
        first, best = ck["step"], ck["best_hand"]
        del ck
    if a.codec_lr_scale != 1 and len(opt.param_groups) == 1:
        split_codec_group(opt, model)
    groups = a.groups
    cfg = dict(
        initialization="random",
        stage_start_step=first,
        trunk=False,
        frames=4,
        source="online RGB",
        blocks_per_rank=128,
        steps=a.updates,
        warmup=128,
        groups=groups,
        lr=a.lr,
        loss="velocity MSE + joint picture loss on DiT endpoint",
        codec_direct="random four-frame blocks, joint picture loss" if a.codec_samples else "evaluation only",
        codec_samples_per_rank=a.codec_samples,
        codec_lr_scale=a.codec_lr_scale,
        codec_lr_ramp=a.codec_lr_ramp,
        activation_checkpointing=False,
        picture_loss="MS-STTD + 0.05 * full-frame LPIPS",
        fused_ms_sttd=a.fused_ms_sttd,
        ms_sttd_scales=MS_STTD_SCALES,
        ms_sttd_weights=[1 / 3] * 3,
        lpips_weight=LPIPS_WEIGHT,
        lpips="squeeze v0.1, full frame",
        parameters=sum(p.numel() for p in params),
        condition_width=2048,
    )
    if rank == 0:
        idfile = out / "swan-id"
        run = base.swanlab.init(
            project="wispell-video",
            name="IKEA-90min-FM-sampled-codec" if a.codec_samples else "IKEA-90min-FM-MS-STTD-endpoint",
            mode="online",
            on_online_error="raise",
            config=cfg,
            log_dir=str(out / "swanlog"),
            **(
                {"id": idfile.read_text().strip(), "resume": "must"}
                if idfile.exists()
                else {}
            ),
        )
        idfile.write_text(run.id)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        print("ONLINE", run.url, flush=True)
        if first and (out / "eval.jsonl").exists():
            saved = json.loads((out / "eval.jsonl").read_text().splitlines()[-1])
            if saved.pop("step") == first:
                base.swanlab.log(
                    {"train_fixed/" + k: v for k, v in saved.items()}, step=first
                )
        monitor = Utilization()
    reader = ThreadPoolExecutor(
        max_workers=3, initializer=torch.cuda.set_device, initargs=(rank,)
    )
    stream = base.prefetched_spans(
        src, packs, first, a.updates, rank, 4, reader, depth=6
    )
    dist.barrier()
    for step in range(first + 1, a.updates + 1):
        begin = time.monotonic()
        eff_lr = (
            a.lr
            * min(1.0, step / 128)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.updates)))
        )
        opt.param_groups[0]["lr"] = eff_lr
        codec_scale = a.codec_lr_scale
        if a.codec_lr_ramp:
            start, duration = a.codec_lr_ramp
            fraction = min(1., max(0., (step - start) / duration))
            codec_scale = 1. + (a.codec_lr_scale - 1.) * fraction
        if len(opt.param_groups) == 2:
            opt.param_groups[1]["lr"] = eff_lr * codec_scale
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        totals = torch.zeros(3, device="cuda", dtype=torch.double)
        selected = set(random.Random(92371 + step * 4 + rank).sample(range(128), a.codec_samples))
        codec_totals = totals.new_zeros(2)
        desc, raw = next(stream)
        span_count = torch.tensor(desc[1], device="cuda", dtype=torch.int64)
        dist.all_reduce(span_count)
        # Effective edges per rank; gradients and metrics are averaged over ranks.
        edge_count = 512 - span_count.item() / dist.get_world_size()
        seen = 0
        for j in range(desc[1]):
            if j:
                desc, raw = next(stream)
            st, _, r, offset, n = desc
            assert st == step
            raw = raw[-(n + 1) :].cuda(non_blocking=True)
            history = patch_means(raw[:-1])
            train_span(
                model,
                metric,
                raw,
                history,
                groups[rank],
                1230000000 + (step * 4 + rank) * 256 + seen,
                edge_count,
                totals,
                fused_ms_sttd=a.fused_ms_sttd,
            )
            if selected:
                for index in range(n):
                    if seen + index in selected:
                        train_codec_block(model, metric, raw[index + 1:index + 2], a, codec_totals)
            seen += n
            del history, raw
        assert seen == 128
        average_gradients(params)
        audit = {}
        if step == first + 1:
            probes = dict(
                encoder=model.analysis,
                decoder=model.synthesis,
                refinement=model.decoder.combine[-1].weight,
                compressor=model.condition.encoder.encode[-1].weight,
                dit=model.head.patch.weight,
            )
            before = {k: p.detach().clone() for k, p in probes.items()}
            audit = {k + "_grad": p.grad.norm().item() for k, p in probes.items()}
        norm = nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        if step == first + 1:
            audit.update(
                {
                    k + "_update": (p.detach() - before[k]).abs().max().item()
                    for k, p in probes.items()
                }
            )
            assert all(math.isfinite(v) and v > 0 for v in audit.values()), audit
            if rank == 0:
                (out / "first-update.json").write_text(json.dumps(audit, indent=2))
        dist.all_reduce(totals)
        if selected:
            dist.all_reduce(codec_totals)
        torch.cuda.synchronize()
        sec = torch.tensor(time.monotonic() - begin, device="cuda", dtype=torch.double)
        dist.all_reduce(sec, op=dist.ReduceOp.MAX)
        peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device="cuda")
        peaks = torch.empty(dist.get_world_size(), device="cuda")
        dist.all_gather_into_tensor(peaks, peak)
        if rank == 0:
            fm, d_sttd, d_lp = (totals / dist.get_world_size()).tolist()
            c_sttd, c_lp = (codec_totals / dist.get_world_size()).tolist()
            ds = dict(
                step=step,
                epoch=step * 512 / packs.total,
                lr=eff_lr,
                codec_lr=eff_lr * codec_scale,
                velocity_mse=fm,
                dit_ms_sttd=d_sttd,
                dit_picture_loss=joint_picture_loss(d_sttd, d_lp),
                dit_lpips=d_lp,
                codec_ms_sttd=c_sttd,
                codec_lpips=c_lp,
                loss=fm + joint_picture_loss(d_sttd, d_lp) + joint_picture_loss(c_sttd, c_lp),
                grad_norm=norm.item(),
                **{
                    f"rank{i}_peak_allocated_gib": x
                    for i, x in enumerate(peaks.tolist())
                },
                seconds=sec.item(),
                blocks_per_sec=512 / sec.item(),
                **monitor.record(begin, time.monotonic()),
            )
            print("UPDATE", json.dumps(ds), flush=True)
            with (out / "steps.jsonl").open("a") as f:
                f.write(json.dumps(ds) + "\n")
            base.swanlab.log({"train/" + k: v for k, v in ds.items()}, step=step)
        if step in (4, 32, first + 4) or step % 64 == 0 or step == a.updates:
            metrics = evaluate(model, src, rank, step, out)
            if rank == 0:
                if metrics["hand_psnr"] > best:
                    best = metrics["hand_psnr"]
                    atomic_save(
                        dict(model=model.state_dict(), step=step), out / "best-hand.pt"
                    )
                atomic_save(
                    dict(
                        step=step,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        config=cfg,
                        best_hand=best,
                    ),
                    ckpath,
                )
                with (out / "eval.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=step, **metrics)) + "\n")
                base.swanlab.log(
                    {"train_fixed/" + k: v for k, v in metrics.items()}, step=step
                )
                print("EVAL", step, metrics, flush=True)
            dist.barrier()
    stream.close()
    reader.shutdown()
    if rank == 0:
        monitor.close()
        base.swanlab.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fused-ms-sttd", action="store_true")
    p.add_argument("--perceptual-cache", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--groups", type=int, nargs=4, default=[4, 4, 4, 4])
    p.add_argument("--codec-lr-scale", type=float, default=1.)
    p.add_argument("--codec-lr-ramp", type=int, nargs=2, metavar=("START", "DURATION"))
    p.add_argument("--codec-samples", type=int, default=0, choices=range(129), metavar="0..128")
    args = p.parse_args()
    if not math.isfinite(args.codec_lr_scale) or args.codec_lr_scale <= 0:
        p.error("codec learning rate scale must be positive and finite")
    if args.codec_lr_ramp and (args.codec_lr_ramp[0] < 0 or args.codec_lr_ramp[1] < 1):
        p.error("invalid codec learning rate ramp")
    main(args)
