"""Frozen Direct128 and a fresh residual vector field."""
import os
import mmap
import torch
import torch.distributed as dist
from pathlib import Path

FLOW = ("flow.", "dec_read.", "base_condition.")


class StreamingLatents:
    """Fill shared cache pages in first-use order without changing shuffled sequences."""

    def __init__(self, clips, cache, world, rank, batch_size):
        import numpy as np
        self.clips, self.cache = clips, cache
        self.world, self.rank, self.batch_size = world, rank, batch_size
        # Match batches(0): 16 loader batches per rank, concatenated by rank.
        width = 16 * world * batch_size
        items = clips.items
        clips.items = [v for i in range(0, len(items), width) for r in range(world)
                       for v in items[i+r:i+width:world]]
        sizes = [item[3] // 4000 - left for item, left in clips.items]
        self.edges = np.cumsum([0] + sizes)
        if self.edges[-1] != len(cache) or min(sizes) < 1:
            raise ValueError("invalid packed audio offsets")
        self.loaded = np.zeros(len(items), dtype=bool)

    def ready(self, order, length, window, codec, workers):
        # Large concurrent runs can stream a bounded part of the same permutation.
        # The two ranks must finish reading before rank 0 discards shared pages.
        if not hasattr(self.cache, "_page_store"):
            yield from self._fill(order, length, window, codec, workers)
            return
        for part in order.split(window * 128):
            yield from self._fill(part, length, window, codec, workers)
            dist.barrier()
            if self.rank == 0:
                self.cache._page_store.madvise(mmap.MADV_REMOVE)
            dist.barrier()
            self.loaded.fill(False)

    def _fill(self, order, length, window, codec, workers):
        import numpy as np
        if self.loaded.all():
            yield order
            return
        batches, ends = [], []
        planned = self.loaded.copy()
        chunks = order.split(window)
        for chunk in chunks:
            starts = chunk.numpy()
            first = self.edges.searchsorted(starts, side="right") - 1
            last = self.edges.searchsorted(np.minimum(starts + length, len(self.cache)))
            ids = np.fromiter((j for lo, hi in zip(first, last) for j in range(lo, hi)), dtype=np.int64)
            ids = np.unique(ids[~planned[ids]])
            planned[ids] = True
            ids = ids[self.rank::self.world].tolist()
            batches.extend(ids[i:i+self.batch_size] for i in range(0, len(ids), self.batch_size))
            ends.append(len(batches))
        loader = torch.utils.data.DataLoader(
            self.clips, batch_sampler=batches, num_workers=workers, pin_memory=True,
            generator=torch.Generator().manual_seed(41))
        it = iter(loader)
        cursor = 0
        for chunk, end in zip(chunks, ends):
            while cursor < end:
                x, mask = next(it)
                ids = batches[cursor]
                cursor += 1
                rows = torch.cat([torch.arange(self.edges[i], self.edges[i+1]) for i in ids])
                if not torch.equal(mask.sum(1), torch.from_numpy(self.edges[np.add(ids, 1)] - self.edges[ids])):
                    raise ValueError("packed audio validity mismatch")
                x = x.cuda(non_blocking=True)
                z = codec.stats.normalize(codec.encode(x)[0])
                starts = ~torch.nn.functional.pad(mask[:, :-1], (1, 0), value=False)
                data = torch.cat((z.flatten(2), starts.cuda()[..., None].float(),
                                  x.reshape(len(x), -1, 4000)), -1)[mask.cuda()].half().cpu()
                if not torch.isfinite(data).all():
                    raise ValueError("nonfinite streaming latent")
                self.cache.index_copy_(0, rows, data)
            dist.barrier()
            yield chunk
        self.loaded = planned


def init_flow_stage(model, args):
    ck = torch.load(args.fresh_flow_from, weights_only=True, map_location="cpu", mmap=True)
    for key in ("direct_slots", "sequence", "history_blocks", "span", "audio_set", "manifests", "codec"):
        if key=="audio_set":
            import json
            assert Path(ck["config"][key]).resolve()==Path(json.loads((Path(args.audio_set)/"report.json").read_text())["parent"]).resolve()
            continue
        if key=="manifests":
            assert Path(ck["config"][key]).samefile(args.manifests)
            continue
        if ck["config"][key] != vars(args)[key]:
            raise ValueError(f"Direct mismatch: {key}")
    frozen = {k for k in model.state_dict() if not k.startswith(FLOW)}
    if set(ck["model"]) != frozen:
        raise ValueError("need exactly the Direct stage state")
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not unexpected and set(missing) == set(model.state_dict()) - frozen
    for k, p in model.named_parameters():
        p.requires_grad_(k.startswith(FLOW))
    for module in (model.encoder, model.enc_read, model.direct, model.direct_read):
        module.eval()
    args.parent_step, args.parent_epoch = ck["step"], ck["epoch"]
    print("Direct parent", args.parent_step, "fresh Flow parameters",
          sum(p.numel() for p in model.parameters() if p.requires_grad))


def shared_cache(rows, *, bounded=False):
    # Linux anonymous shared file, auto-released after both ranks exit.
    size = rows * 8097 * 2
    info = [None]
    if dist.get_rank() == 0:
        available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])*1024
        # A bounded run touches at most 128 windows of 4096 blocks plus
        # at most two 65-block clips per 128-block sequence.
        required = min(size, 18 * 1024**3) if bounded else size
        if available < required + 96*1024**3:
            raise MemoryError(f"cache needs {required} bytes plus headroom, available {available}")
        fd = os.memfd_create("wispell-flow-cache")
        os.ftruncate(fd, size)
        info[0] = f"/proc/{os.getpid()}/fd/{fd}"
    dist.broadcast_object_list(info)
    if dist.get_rank():
        fd = os.open(info[0], os.O_RDWR)
    buf = mmap.mmap(fd, size)
    dist.barrier()
    os.close(fd)
    cache = torch.frombuffer(buf, dtype=torch.float16).view(rows, 8097)
    if bounded:
        cache._page_store = buf
    return cache


@torch.inference_mode()
def assess(model, codec, mel, samples, rates, step_counts=(0, 1, 4, 8)):
    # Batch all prefix lengths together. Each row feeds back only its own outputs.
    result = {}
    for split, (z, x, lengths) in samples.items():
        n = len(lengths)
        ids = model.encode(z)
        code = model.encoder.fsq.unpack(ids)
        noise = torch.randn(z.shape, device=z.device,
                            generator=torch.Generator(device=z.device).manual_seed(71))
        keep = torch.tensor(rates,device=z.device).repeat_interleave(n)[:,None]
        batch = len(keep)
        for steps in step_counts:
            ys = []
            mem = z.new_zeros(batch, 1, 32, model.memory_dim)
            for t in range(max(lengths)):
                q = code[:,t:t+1].repeat(len(rates),1,1,1)
                start = noise[:,t:t+1].repeat(len(rates),1,1,1)
                seg = keep.new_zeros(mem.shape[:2])
                with torch.autocast("cuda", torch.bfloat16):
                    y = model.sample_latent(start, q, keep, mem, seg, None, steps)
                ys.append(y)
                if t + 1 < max(lengths):
                    mem[:, -1:] = model.memory(y, q, keep)
                    mem = torch.cat((mem[:, -model.history_blocks:],torch.zeros_like(mem[:,:1])),1)
            pred = torch.cat(ys,1)
            wav = torch.cat([codec.decode(codec.stats.restore(v))[0] for v in pred.split(4)])
            scores = []
            for i, length in enumerate(lengths):
                b = wav[i::n,:4000*length]
                a = x[i:i+1,:4000*length].expand_as(b)
                snr = 20*torch.log10(a.norm(dim=1).clamp_min(1e-9)/(a-b).norm(dim=1).clamp_min(1e-9))
                scores.append(torch.stack([snr,mel(b,a)]))
            mode = f"flow{steps}" if steps else "direct"
            for key, values in zip(("snr","mel"), torch.stack(scores).mean(0)):
                result[f"{key}/{split}_{mode}"] = values.tolist()
    return result
