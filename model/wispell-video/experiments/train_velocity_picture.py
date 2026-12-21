"""Train a conditional velocity field with one uniform time per observed video block."""

import argparse
import contextlib
import json
import math
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pynvml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import train_full_picture as picture
from cache_velocity_inputs import FrozenInputs


class Velocity(picture.Render):
    def forward(self, h, prev, eps, coarse, start, target, t):
        with picture.amp():
            memory = picture.history_memories(self.head.memory, coarse, prev, start)
            context = self.head.prepare(h, [prev], memory=memory)
            z = torch.lerp(eps, target.float(), t[:, None, None, None])
            return self.head(context, z, t, eps)


def train_span(net, segment, seed, group, sync_last, stats):
    grids, coarse, hidden = segment
    for lo in range(0, len(hidden), group):
        hi = min(lo + group, len(hidden))
        noise, times = [], []
        for i in range(lo, hi):
            rng = torch.Generator(device="cuda").manual_seed(seed + i)
            noise.append(
                torch.randn(grids[i : i + 1].shape, device="cuda", generator=rng)
            )
            times.append(torch.rand(1, device="cuda", generator=rng))
        eps = torch.cat(noise) * 0.5
        t = torch.cat(times)
        target = grids[lo + 1 : hi + 1]
        sync = sync_last and hi == len(hidden)
        with contextlib.nullcontext() if sync else net.no_sync():
            velocity = net(
                hidden[lo:hi], grids[lo:hi], eps, coarse[: hi - 1], lo, target, t
            )
            loss = (
                (velocity.float() - (target.float() - eps)).square().flatten(1).mean(1)
            )
            (loss.sum() / 128).backward()
        stats.add_(torch.stack((loss.detach().double().sum(), t.double().sum())))


class Utilization:
    def __init__(self):
        pynvml.nvmlInit()
        self.devices = [int(i) for i in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.devices]
        self.pending = deque(maxlen=2000)
        self.lock = threading.Lock()
        self.recent = deque(maxlen=32)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        while not self.stop.is_set():
            values = [pynvml.nvmlDeviceGetUtilizationRates(h).gpu for h in self.handles]
            with self.lock:
                self.pending.append((time.monotonic(), values))
            self.stop.wait(0.25)

    def record(self, begin, end):
        with self.lock:
            rows = [v for ts, v in self.pending if begin <= ts <= end]
        if not rows:
            return {}
        self.recent.append(rows)
        average = np.mean([v for step in self.recent for v in step], axis=0)
        return {
            f"gpu{i}_mean_32": float(v)
            for i, v in zip(self.devices, average, strict=True)
        }

    def close(self):
        self.stop.set()
        self.thread.join()
        pynvml.nvmlShutdown()


@torch.inference_mode()
def evaluate(src, render, rank, out, step):
    render.eval()
    scores = picture.evaluate(
        src, render, [(rank * len(src.rows) // 4, 1, 8)], step, out, False
    )
    rec = next(
        i for i, r in enumerate(src.rows) if Path(r["file"]).name.startswith("0013_")
    )
    seg = src.segment(rec, 53, 72)
    sums = torch.zeros(3, device="cuda", dtype=torch.double)
    for i in range(rank, 72, 4):
        gt = picture.target(seg, i)
        pred = picture.output(render, src, seg, i, 700000 + rec * 100000 + 53)
        error = (pred - gt).square()
        hand = error[:, :, 180:324, 490:634].mean()
        sums[0] += error.mean()
        sums[1] += hand
        if i < 17:
            sums[2] += hand
    dist.all_reduce(sums)
    for title, s, n in zip(
        ("clip_psnr", "hand_psnr", "active_hand_psnr"),
        sums.tolist(),
        (72, 72, 17),
        strict=True,
    ):
        scores[title] = -10 * math.log10(s / n)
    render.train()
    return scores


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def main(a):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    picture.cv2.setNumThreads(1)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 4
    out = a.out
    root = Path((out / "cache-path").read_text().strip())
    assert (root / "ready").is_file()
    src = picture.Source(a)
    cache = FrozenInputs(root, src)
    packs = picture.Packs(src.rows, 128, 1981)
    assert len(src.rows) == 50 and packs.total == 32350
    latest = out / "checkpoint.pt"
    ckpath = latest if latest.exists() else a.head
    head = picture.load_head(ckpath).train()
    head.seed_velocity.requires_grad_(False)
    render = picture.Render(head)
    net = DDP(
        Velocity(head),
        device_ids=[rank],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    params = [p for p in head.parameters() if p.requires_grad]
    ck = torch.load(ckpath, weights_only=True, mmap=True, map_location="cpu")
    first = ck["step"]
    cfg = ck["config"]
    origin = cfg.get("velocity_origin", first)
    assert origin == 1408
    opt = torch.optim.AdamW(params, fused=True)
    opt.load_state_dict(ck["optimizer"])
    best = ck.get("best_hand", float("-inf"))
    del ck
    cfg = dict(
        cfg,
        velocity_origin=origin,
        objective="uniform-time latent velocity MSE",
        train_flow_calls=1,
        decoded_flow_steps=2,
        velocity_updates=a.updates,
    )
    if rank == 0:
        run_id = out / "swan-id"
        run = picture.swanlab.init(
            project="wispell-video",
            name="IKEA-90min-standard-FM-10k",
            config=cfg,
            mode="online",
            on_online_error="raise",
            log_dir=str(out / "swanlog"),
            **(
                {"id": run_id.read_text().strip(), "resume": "must"}
                if run_id.exists()
                else {}
            ),
        )
        run_id.write_text(run.id)
        print("ONLINE", getattr(run, "url", None), run.id, flush=True)
        monitor = Utilization()
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
    group = a.groups[rank]
    stop = origin + a.updates
    dist.barrier()
    for step in range(first + 1, stop + 1):
        begin = time.monotonic()
        lr = (
            cfg["learning_rate"]
            * min(1, step / cfg["warmup"])
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / cfg["steps"])))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        stats = torch.zeros(2, device="cuda", dtype=torch.double)
        seen = 0
        for rec, start, n in packs.pack((step - 1) * 4 + rank):
            seed = 1230000000 + (step * 4 + rank) * 256 + seen
            seen += n
            train_span(
                net, cache.segment(rec, start, n), seed, group, seen == 128, stats
            )
        assert seen == 128
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        dist.all_reduce(stats)
        torch.cuda.synchronize()
        sec = torch.tensor(time.monotonic() - begin, device="cuda", dtype=torch.double)
        dist.all_reduce(sec, op=dist.ReduceOp.MAX)
        nupdate = step - origin
        if rank == 0:
            end = time.monotonic()
            ds = dict(
                velocity_mse=stats[0].item() / 512,
                mean_t=stats[1].item() / 512,
                lr=lr,
                grad_norm=norm.item(),
                blocks_per_sec=512 / sec.item(),
                seconds=sec.item(),
                epoch=nupdate * 512 / packs.total,
                optimizer_step=step,
                **monitor.record(begin, end),
            )
            print("UPDATE", nupdate, json.dumps(ds), flush=True)
            with (out / "steps.jsonl").open("a") as f:
                f.write(json.dumps(ds) + "\n")
            picture.swanlab.log({"train/" + k: v for k, v in ds.items()}, step=nupdate)
        if nupdate in (8, 32) or nupdate % 64 == 0 or step == stop:
            scores = evaluate(src, render, rank, out, step)
            if rank == 0:
                if scores["hand_psnr"] > best:
                    best = scores["hand_psnr"]
                    atomic_save(
                        dict(step=step, model=head.state_dict()), out / "best-hand.pt"
                    )
                atomic_save(
                    dict(
                        step=step,
                        model=head.state_dict(),
                        optimizer=opt.state_dict(),
                        config=cfg,
                        best_hand=best,
                    ),
                    latest,
                )
                with (out / "eval.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=step, **scores)) + "\n")
                picture.swanlab.log(
                    {"train_fixed/" + k: v for k, v in scores.items()}, step=nupdate
                )
                print("EVAL", nupdate, json.dumps(scores), flush=True)
            dist.barrier()
    if rank == 0:
        monitor.close()
        picture.swanlab.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "trunk", "decoder", "encoder", "stats", "head", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch", type=int, help=argparse.SUPPRESS)
    p.add_argument("--updates", type=int, default=10000)
    p.add_argument("--groups", type=int, nargs=4, default=[8, 8, 8, 4])
    main(p.parse_args())
