"""GPU-only parity benchmark for the 257-block causal cache configuration."""
from compact_audio_cache import compact_cache
from train_audio_flow import Clips, ContinuousAudioCodec
from collections import Counter
from torch.utils.data import DataLoader
import argparse
import torch
import time


def main():
    parser = argparse.ArgumentParser()
    for arg in ["audio-set", "manifests", "codec"]:
        parser.add_argument("--" + arg, required=True)
    a = parser.parse_args()
    a.seed, a.span = 41, 257
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    ds = Clips(a)
    print(len(ds), ds.counts, sum(ds.counts.values()) / len(ds) / 257)
    print(
        "total slots",
        len(ds) * 257,
        "warm",
        sum(v for _, v in ds.items),
        "padding",
        len(ds) * 257 - sum(ds.counts.values()) - sum(v for _, v in ds.items),
    )
    ds.items = ds.items[::2]
    loader = DataLoader(
        ds, batch_size=4, num_workers=8, pin_memory=True, prefetch_factor=2
    )
    it = iter(loader)
    codec = ContinuousAudioCodec()
    codec.load_state_dict(
        torch.load(a.codec, map_location="cpu", weights_only=True)["model"]
    )
    codec.requires_grad_(False).eval().cuda()

    cache = torch.empty((16448, 12193), dtype=torch.float16).share_memory_()

    def baseline(batches, times):
        parts = []

        def mark(key):
            evt = torch.cuda.Event(enable_timing=True)
            evt.record()
            times.append((key, evt))

        mark("start")
        for x, mask in batches:
            x = x.cuda(non_blocking=True)
            mark("input")
            z = codec.stats.normalize(codec.encode(x)[0])
            mark("continuous")
            starts = ~torch.nn.functional.pad(mask[:, :-1], (1, 0), value=False)
            data = torch.cat([z.flatten(2), starts.cuda().float().unsqueeze(-1)], -1)
            data = torch.cat([data, x.reshape(len(x), -1, 4000)], -1)
            mark("pack")
            cold = codec.stats.normalize(codec.encode(x.reshape(-1, 4000))[0])
            mark("cold")
            data = torch.cat([data, cold.reshape(len(x), -1, 4096)], -1)
            parts.append(data[mask.cuda()].half())
            mark("pack")
        good = torch.cat(parts).cpu()
        mark("transfer")
        assert torch.isfinite(good).all()
        mark("check")
        return good

    def run(fn, batches):
        torch.cuda.synchronize()
        t = time.perf_counter()
        events = []
        u = fn(batches, events)
        cache[: len(u)].copy_(u)
        torch.cuda.synchronize()
        timing = Counter()
        timing["total"] = time.perf_counter() - t
        for (_, a), (key, b) in zip(events, events[1:]):
            timing[key] += a.elapsed_time(b) * 0.001
        return u, timing

    tot = [Counter(), Counter()]
    count = 0
    for i in range(7):
        batches = [next(it) for _ in range(16)]
        base, t0 = run(baseline, batches)
        fast, t1 = run(lambda b, t: compact_cache(codec, b, t), batches)
        print(i, len(base), t0, t1)
        for k, sl in zip(
            ["continuous", "boundary", "audio", "cold"],
            [slice(4096), slice(4096, 4097), slice(4097, 8097), slice(8097, None)],
        ):
            a, b = base[:, sl], fast[:, sl]
            if not torch.equal(a, b):
                d = (a.float() - b.float()).abs()
                print(
                    "mismatch",
                    k,
                    (d > 0).sum().item(),
                    d.max().item(),
                    (d.max(1).values > 0).sum().item(),
                    torch.where(d.max(1).values > 0)[0][:6].tolist(),
                )
        assert torch.equal(
            base, fast
        ), "FP16 output changed; do not enable on this backend"
        if i:
            count += len(base)
            tot[0] += t0
            tot[1] += t1
    for t in tot:
        print(count, t, count / t["total"], count / (t["continuous"] + t["cold"]))


if __name__ == "__main__":
    main()
