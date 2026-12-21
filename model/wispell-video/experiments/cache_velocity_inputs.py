"""Ephemeral node-local cache of frozen BF16 grids and codes for the velocity objective."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


class FrozenInputs:
    def __init__(self, root, source):
        self.root = Path(root)
        self.source = source
        self.maps = {}

    def paths(self, record):
        return [self.root / f"{record}-{key}.npy" for key in ("grid", "code")]

    @torch.no_grad()
    def build(self, rank, world):
        rows = self.source.rows
        assignment = [[] for _ in range(world)]
        loads = [0] * world
        for i in sorted(range(len(rows)), key=lambda r: -rows[r]["used_frames"]):
            dst = loads.index(min(loads))
            assignment[dst].append(i)
            loads[dst] += rows[i]["used_frames"]
        with ThreadPoolExecutor(max_workers=1) as reader:
            for record in assignment[rank]:
                length = rows[record]["used_frames"] // 4
                spans = [
                    (start, min(128, length - start)) for start in range(1, length, 128)
                ]
                future = reader.submit(self.source.read, record, *spans[0])
                for j, (start, count) in enumerate(spans):
                    rgb = future.result()
                    if j + 1 < len(spans):
                        future = reader.submit(self.source.read, record, *spans[j + 1])
                    _, grid, code = self.source.encode_span(record, start, count, rgb)
                    if j == 0:
                        files = [
                            np.lib.format.open_memmap(
                                path,
                                mode="w+",
                                dtype=np.uint16,
                                shape=(length, *x.shape[1:]),
                            )
                            for path, x in zip(
                                self.paths(record), (grid, code), strict=True
                            )
                        ]
                    first = int(j > 0)
                    for f, x in zip(files, (grid, code), strict=True):
                        f[start - 1 + first : start + count] = (
                            x[first:].contiguous().view(torch.uint16).cpu().numpy()
                        )
                del files
                print("cached", rank, record, length, flush=True)
        dist.barrier()

    @torch.no_grad()
    def segment(self, record, start, count):
        if record not in self.maps:
            self.maps[record] = [
                torch.from_numpy(np.load(path, mmap_mode="c")).view(torch.bfloat16)
                for path in self.paths(record)
            ]
        grid, code = [x[start - 1 : start + count].cuda() for x in self.maps[record]]
        coarse, hidden = self.source.condition(grid, code)
        return grid, coarse, hidden

    @torch.no_grad()
    def check(self, rank):
        rec = rank * len(self.source.rows) // dist.get_world_size()
        stats = {}
        for start, n in [(1, 8), (19, 13), (125, 11)]:
            _, g, c, h = self.source.segment(rec, start, n)
            alt = self.segment(rec, start, n)
            for name, x, y in zip(
                ("grid", "coarse", "condition"), (g, c, h), alt, strict=True
            ):
                diff = (x.float() - y.float()).norm() / x.float().norm().clamp_min(
                    1e-12
                )
                stats[name] = max(stats.get(name, 0.0), diff.item())
        print("cache_check", rank, stats, flush=True)
        assert max(stats.values()) < 0.01, stats
