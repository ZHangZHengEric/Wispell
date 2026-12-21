"""Train the two-step DiT visual head on all observed IKEA training blocks with DDP."""

import argparse
import bisect
import contextlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import swanlab
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from audit_hard_pixels import load_head
from fit_dit_clip import DisplayCodec, FrozenTrunk, amp
from prepare_train_grids import packets
from pretrain_visual import read_frames
from region_codec import RegionCodec
from wispell_video.model import SpatialMemory, coordinates
from wispell_video.picture_loss import block_picture_loss


class Packs:
    """An infinite sequence of shuffled complete passes. Retain every recording tail."""

    def __init__(self, rows, length, seed):
        self.length = length
        self.seed = seed
        self.chunks = [
            (r, start, min(length, row["used_frames"] // 4 - start))
            for r, row in enumerate(rows)
            for start in range(1, row["used_frames"] // 4, length)
        ]
        self.total = sum(n for _, _, n in self.chunks)
        self.cached = {}

    def pack(self, index):
        cursor, remaining = index * self.length, self.length
        result = []
        while remaining:
            epoch, local = divmod(cursor, self.total)
            if epoch not in self.cached:
                chunks = self.chunks.copy()
                random.Random(self.seed + epoch).shuffle(chunks)
                ends = np.cumsum([x[2] for x in chunks]).tolist()
                self.cached = {epoch: (chunks, ends)}
            chunks, ends = self.cached[epoch]
            j = bisect.bisect_right(ends, local)
            record, start, count = chunks[j]
            offset = local - (ends[j - 1] if j else 0)
            take = min(remaining, count - offset)
            result.append((record, start + offset, take))
            cursor += take
            remaining -= take
        return result


class Source:
    def __init__(self, a):
        self.region_cache = {} if getattr(a, "cache_region_codes", False) else None
        self.folder = a.manifest.parent
        self.rows = json.loads(a.manifest.read_text())["train"]
        self.dc = DisplayCodec(a.decoder, "cuda")
        for m in (self.dc.codec, self.dc.refine):
            m.eval().requires_grad_(False)
        self.encoder = RegionCodec().cuda().eval().requires_grad_(False)
        self.encoder.load_state_dict(
            torch.load(a.encoder, weights_only=True, map_location="cpu")
        )
        stats = torch.load(a.stats, weights_only=True, map_location="cpu")
        self.mean = stats["mean"].cuda().reshape(1, 2048)
        self.std = stats["std"].cuda().reshape(1, 2048).clamp_min(1e-6)
        self.trunk, self.prefix = FrozenTrunk.load(a.trunk)

    def read(self, record, start, count):
        # The previous block supplies the real spatial history. One more preceding
        # block supplies the previous block's own regional-encoder input.
        first = max(0, start - 2)
        return torch.from_numpy(
            read_frames(
                self.folder / self.rows[record]["file"],
                first * 4,
                (start + count - first) * 4,
                native=True,
                max_edge=1024,
            )
        ).unflatten(0, (-1, 4))

    @torch.no_grad()
    def segment(self, record, start, count, raw=None):
        rgb, grids, code = self.encode_span(record, start, count, raw)
        coarse, hidden = self.condition(grids, code)
        return rgb, grids, coarse, hidden

    @torch.no_grad()
    def encode_span(self, record, start, count, raw=None):
        if raw is None:
            raw = self.read(record, start, count)
        raw = raw.cuda(non_blocking=True)
        offset = min(2, start)
        grids, codes = [], []
        for j in range(0, len(raw), 8):
            rgb = raw[j : j + 8]
            with amp():
                g = (
                    self.dc.codec.encode_blocks(
                        rgb.permute(0, 1, 4, 2, 3).float() / 255
                    )[0][:, 0]
                    .contiguous()
                    .bfloat16()
                )
            grids.append(g)
        grids = torch.cat(grids)
        begin = max(1, offset - 1)
        if offset == 1:
            codes.append(self.mean.new_zeros(1, 2048))
        # Only reuse frozen encoder outputs for full eight-block encoder batches.
        # Partial batches retain their original numerical path. The temporal trunk
        # always sees the current span's history and is evaluated again.
        cache = valid = None
        if self.region_cache is not None:
            if record not in self.region_cache:
                blocks = self.rows[record]["used_frames"] // 4
                self.region_cache[record] = (
                    torch.empty((blocks, 2048), dtype=torch.bfloat16, device="cpu"),
                    np.zeros(blocks, dtype=bool),
                )
            cache, valid = self.region_cache[record]
        for j in range(begin, len(raw), 8):
            n = min(8, len(raw) - j)
            lo = start - offset + j
            span = slice(lo, lo + n)
            if cache is not None and n == 8 and valid[span].all():
                codes.append(cache[span].cuda().float())
                continue
            with amp():
                previous = self.dc.codec.decode_blocks(grids[j - 1 : j + n - 1, None])[
                    0
                ].clamp(0, 1)
            prev_rgb = (
                previous.float()
                .mul(255)
                .round()
                .byte()
                .permute(0, 1, 3, 4, 2)
                .contiguous()
            )
            packet = packets(self.encoder, prev_rgb, raw[j : j + n])
            codes.append(packet.float())
            if cache is not None and n == 8:
                cache[span].copy_(packet)
                valid[span] = True
        code = (
            ((torch.cat(codes) - self.mean) / self.std).clamp(-8, 8).to(torch.bfloat16)
        )
        assert len(code) == count + 1
        return raw[offset:], grids[offset - 1 :], code

    @torch.no_grad()
    def condition(self, grids, code):
        with amp():
            hidden, _ = self.trunk.backbone(torch.cat((self.prefix, code[None]), 1))
        coarse = (
            F.adaptive_avg_pool2d(grids.permute(0, 3, 1, 2), (6, 8))
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        return coarse, hidden[0, -(len(code) - 1):]


def prefetched_spans(src, packs, first, steps, rank, world, reader, depth=3):
    """Read ahead across short video tails while yielding the original pack order."""
    if depth < 1:
        raise ValueError("prefetch depth must be positive")

    def descriptors():
        for step in range(first + 1, steps + 1):
            spans = packs.pack((step - 1) * world + rank)
            for rec, start, count in spans:
                yield step, len(spans), rec, start, count

    def read(item):
        return src.read(*item[2:]).pin_memory()

    items = iter(descriptors())
    pending = deque()

    def submit():
        item = next(items, None)
        if item is not None:
            pending.append((item, reader.submit(read, item)))

    try:
        for _ in range(depth):
            submit()
        while pending:
            item, future = pending.popleft()
            raw = future.result()
            del future
            submit()
            yield item, raw
            del raw
    finally:
        for _, future in pending:
            future.cancel()


def history_memories(layer, coarse, previous, start):
    """Share the projected coarse prefix; each fine history ends at its own previous block."""

    def project(grids, offset):
        n, h, w, channels = grids.shape
        xy = coordinates(h, w, grids).expand(n, -1, -1, -1)
        phase = (
            grids.new_tensor(
                [
                    (math.sin(i / 32), math.cos(i / 32), 1)
                    for i in range(offset, offset + n)
                ]
            )
            .view(n, 1, 1, 3)
            .expand(n, h, w, 3)
        )
        pos = torch.cat((xy, phase), -1)
        return (layer.key_value(grids) + layer.position(pos)).reshape(
            n, h * w, 2, 4, 64
        )

    prefix = project(coarse, 0) if len(coarse) else None
    fine = project(previous, start)
    result = []
    for b, item in enumerate(fine):
        length = start + b
        tagged = torch.cat((prefix[:length].flatten(0, 1), item)) if length else item
        k, v = tagged.permute(1, 2, 0, 3).unbind()
        # This read has already restricted both tensors to the causal prefix.
        stamps = torch.cat(
            (
                torch.arange(length, device=item.device).repeat_interleave(
                    coarse.shape[1] * coarse.shape[2]
                ),
                torch.full((len(item),), length, device=item.device),
            )
        )
        result.append(SpatialMemory(k[None], v[None], stamps))
    return result


class Render(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h, history, eps, coarse=None, start=0):
        with amp():
            if coarse is None:
                c = self.head.prepare(h, history)
            else:
                mem = history_memories(self.head.memory, coarse, history, start)
                c = self.head.prepare(h, [history], memory=mem)
            mid = eps + 0.5 * self.head(c, eps, eps.new_zeros(len(h)), eps)
            return mid + 0.5 * self.head(c, mid, eps.new_full((len(h),), 0.5), eps)


def output(model, source, seg, i, seed):
    raw, g, coarse, h = seg
    history = [coarse[j : j + 1] for j in range(i)] + [g[i : i + 1]]
    gen = torch.Generator(device="cuda").manual_seed(seed + i)
    eps = torch.randn(g[i : i + 1].shape, device="cuda", generator=gen) * 0.5
    return source.dc.decode(model(h[i : i + 1], history, eps))


def target(seg, i):
    return seg[0][i].cuda().permute(0, 3, 1, 2).float() / 255


def measure(acc, pred, gt):
    q = (pred.detach().float() - gt).square().mean(1).flatten(1)
    worst = q.topk(math.ceil(q.shape[1] / 100), sorted=False).values
    acc.add_(
        torch.stack(
            (
                q.mean().double() * len(q),
                worst.mean().double() * len(q),
                q.new_tensor(len(q)).double(),
            )
        )
    )


def metrics(acc):
    a, b, n = acc.tolist()
    return {
        "psnr": -10 * math.log10(a / n),
        "worst_1pct_rmse_255": 255 * math.sqrt(b / n),
    }


def train_span(
    wrapped, src, seg, seed, effective_blocks, scale, sums, raw_loss, sync_last
):
    """Delay each local backward until its right-hand neighbor has been rendered."""
    count = len(seg[0])
    previous = before = None

    def backward(error, left, right):
        loss = block_picture_loss(error, left, right, effective_blocks, tail=True)
        (scale * loss).backward()
        raw_loss.add_(loss.detach().double())

    # Finish all local backward passes before arming DDP's final reduction.
    local_count = count - int(sync_last)
    with wrapped.no_sync():
        for i in range(local_count):
            gt = target(seg, i)
            pred = output(wrapped, src, seg, i, seed)
            current = pred.float() - gt
            measure(sums, pred, gt)
            if previous is not None:
                backward(previous, before, current[:1].detach())
                before = previous[-1:].detach()
            previous = current
        if previous is not None:
            right = None
            if sync_last:
                with torch.no_grad():
                    right = (
                        output(wrapped.module, src, seg, count - 1, seed)
                        - target(seg, count - 1)
                    )[:1]
            backward(previous, before, right)
            before = previous[-1:].detach()
    if sync_last:
        gt = target(seg, count - 1)
        pred = output(wrapped, src, seg, count - 1, seed)
        measure(sums, pred, gt)
        backward(pred.float() - gt, before, None)


def group_output(model, src, seg, start, end, seed):
    _, g, coarse, h = seg
    previous = g[start:end]
    noise = (
        torch.cat(
            [
                torch.randn(
                    g[i : i + 1].shape,
                    device=g.device,
                    generator=torch.Generator(device=g.device).manual_seed(seed + i),
                )
                for i in range(start, end)
            ]
        )
        * 0.5
    )
    z = model(h[start:end], previous, noise, coarse[: end - 1], start)
    return src.dc.decode(z).unflatten(0, (end - start, 4))


def train_grouped(
    wrapped,
    src,
    seg,
    seed,
    effective_blocks,
    scale,
    sums,
    raw_loss,
    sync_last,
    group_size,
):
    count = len(seg[0])
    before = None
    for start in range(0, count, group_size):
        end = min(start + group_size, count)
        # A single detached neighbour bounds activation memory independently of span length.
        right = None
        if end < count:
            with torch.no_grad():
                right = (
                    group_output(wrapped.module, src, seg, end, end + 1, seed)[0, :1]
                    - target(seg, end)[:1]
                )
        context = (
            contextlib.nullcontext()
            if sync_last and end == count
            else wrapped.no_sync()
        )
        with context:
            pred = group_output(wrapped, src, seg, start, end, seed)
            gt = seg[0][start:end].permute(0, 1, 4, 2, 3).float() / 255
            err = pred.float() - gt
            losses = []
            for k, e in enumerate(err):
                left = before if k == 0 else err[k - 1, -1:].detach()
                after = right if k + 1 == len(err) else err[k + 1, :1].detach()
                losses.append(
                    block_picture_loss(e, left, after, effective_blocks, tail=True)
                )
            loss = torch.stack(losses).sum()
            (scale * loss).backward()
            measure(sums, pred.flatten(0, 1), gt.flatten(0, 1))
            raw_loss.add_(torch.stack(losses).detach().double().sum())
            before = err[-1, -1:].detach().clone()


@torch.no_grad()
def evaluate(src, wrapper, chunks, step, out, make_sample):
    totals = torch.zeros(2, 3, device="cuda", dtype=torch.float64)
    for rec, start, count in chunks:
        seg = src.segment(rec, start, count)
        for i in range(count):
            gt = target(seg, i)
            sample = output(wrapper, src, seg, i, 700000 + rec * 100000 + start)
            direct = src.dc.decode(seg[1][i + 1 : i + 2].float())
            measure(totals[0], sample, gt)
            measure(totals[1], direct, gt)
            if make_sample and i == 0 and dist.get_rank() == 0:
                images = torch.cat((gt[-1], direct[-1], sample[-1]), dim=-1)
                bgr = (
                    images.permute(1, 2, 0)
                    .mul(255)
                    .round()
                    .clamp(0, 255)
                    .byte()
                    .cpu()
                    .numpy()[:, :, ::-1]
                )
                if not cv2.imwrite(str(out / f"train-input-codec-dit-{step}.jpg"), bgr):
                    raise OSError("failed to write training sample")
    dist.all_reduce(totals)
    result = metrics(totals[0])
    result.update({"codec_" + k: v for k, v in metrics(totals[1]).items()})
    result["blocks"] = int(totals[0, 2].item() / 4)
    return result


def train(a):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if len(a.dit_batch) not in (1, world):
        raise ValueError("supply one DiT batch size or one per rank")
    group_size = a.dit_batch[0] if len(a.dit_batch) == 1 else a.dit_batch[rank]
    src = Source(a)
    packs = Packs(src.rows, a.length, 1981)
    assert len(src.rows) == 50 and packs.total == 32350
    net = load_head(a.head).train()
    net.seed_velocity.requires_grad_(False)
    wrapped = DDP(
        Render(net),
        device_ids=[local],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, fused=True)
    a.out.mkdir(exist_ok=True, parents=True)
    config = dict(
        head=str(a.head),
        steps=a.steps,
        world=world,
        sequence_length=a.length,
        blocks=packs.total,
        recordings=len(src.rows),
        scale=a.scale,
        learning_rate=a.lr,
        warmup=a.warmup,
        decoded_flow_steps=2,
        trainable_parameters=sum(p.numel() for p in params),
        objective="unified RGB spatial and temporal worst 1%",
        mode="observed block reconstruction",
    )
    first = 0
    ckpath = a.out / "checkpoint.pt"
    if ckpath.exists():
        ck = torch.load(ckpath, weights_only=True, mmap=True, map_location="cpu")
        if ck["config"] != config:
            raise ValueError("incompatible resume")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first = ck["step"]
        del ck
    if rank == 0:
        (a.out / "config.json").write_text(json.dumps(config, indent=2))
        run = swanlab.init(
            project="wispell-video",
            name=a.out.name,
            mode="online",
            on_online_error="raise",
            config=config,
            **({"id": a.resume_run, "resume": "must"} if a.resume_run else {}),
        )
        print("SwanLab", getattr(run, "url", ""), flush=True)
    eval_record = rank * len(src.rows) // world
    reader = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="decode",
        initializer=torch.cuda.set_device,
        initargs=(local,),
    )
    stream = prefetched_spans(src, packs, first, a.steps, rank, world, reader)
    for step in range(first + 1, a.steps + 1):
        start_time = time.monotonic()
        (span_step, span_count, rec, start, count), raw = next(stream)
        total_spans = sum(len(packs.pack((step - 1) * world + r)) for r in range(world))
        effective_blocks = world * a.length / total_spans
        seen = 0
        lr = (
            a.lr
            * min(1, step / a.warmup)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sums = torch.zeros(3, device="cuda", dtype=torch.float64)
        raw_loss = torch.zeros((), device="cuda", dtype=torch.float64)
        for part in range(span_count):
            if part:
                (span_step, _, rec, start, count), raw = next(stream)
            assert span_step == step
            seg = src.segment(rec, start, count, raw)
            del raw
            seed = 1230000000 + (step * world + rank) * 256 + seen
            batch_args = {"group_size": group_size} if group_size > 1 else {}
            run_span = train_grouped if batch_args else train_span
            run_span(
                wrapped,
                src,
                seg,
                seed,
                effective_blocks,
                a.scale / a.length,
                sums,
                raw_loss,
                sync_last=(seen + count == a.length),
                **batch_args,
            )
            seen += count
            del seg
        assert seen == a.length
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        dist.all_reduce(sums)
        dist.all_reduce(raw_loss)
        stats = metrics(sums)
        sec = time.monotonic() - start_time
        stats.update(
            epoch=step * world * a.length / packs.total,
            lr=lr,
            loss=raw_loss.item() / (world * a.length),
            grad_norm=float(norm),
            blocks_per_sec=world * a.length / sec,
            step_seconds=sec,
        )
        if rank == 0:
            print("optimizer_step", step, json.dumps(stats), flush=True)
            swanlab.log({"train/" + k: v for k, v in stats.items()}, step=step)
        if step == 1 or step % a.save_every == 0 or step == a.steps:
            if rank == 0:
                torch.save(
                    dict(
                        step=step,
                        model=net.state_dict(),
                        optimizer=opt.state_dict(),
                        config=config,
                    ),
                    a.out / "checkpoint.tmp",
                )
                (a.out / "checkpoint.tmp").replace(ckpath)
            dist.barrier()
            complete = step % a.full_every == 0 or step == a.steps
            chunks = packs.chunks[rank::world] if complete else [(eval_record, 1, 8)]
            scores = evaluate(src, wrapped.module, chunks, step, a.out, not complete)
            if complete:
                assert scores["blocks"] == packs.total
            if rank == 0:
                label = "train_full" if complete else "train_fixed"
                print(label, step, json.dumps(scores), flush=True)
                (a.out / f"{label}-{step}.json").write_text(
                    json.dumps(scores, indent=2)
                )
                swanlab.log({label + "/" + k: v for k, v in scores.items()}, step=step)
    stream.close()
    reader.shutdown()
    if rank == 0:
        swanlab.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "trunk", "decoder", "encoder", "stats", "head", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--steps", type=int, default=32768)
    p.add_argument("--lr", type=float, default=0.00004)
    p.add_argument("--scale", type=float, default=43.14225030763999)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--full-every", type=int, default=2048)
    p.add_argument("--resume-run", help="Resume the existing online SwanLab run")
    p.add_argument("--dit-batch", type=int, choices=range(1, 9), nargs="+", default=[1])
    p.add_argument("--cache-region-codes", action="store_true")
    train(p.parse_args())
