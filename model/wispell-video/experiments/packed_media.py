"""Shuffle source-aligned spans without dropping tails or mixing histories."""

import bisect
import hashlib
import json
import math
import random
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path


class MediaPacks:
    def __init__(self, manifests, length, span, seed, image_repeat=1):
        self.length, self.seed = length, seed
        self.shuffle_sources_after = None
        self.chunks = []
        self.grouped = {}
        self.digests = []
        for kind, path in manifests:
            path = Path(path).resolve()
            raw = path.read_bytes()
            self.digests.append((kind, str(path), hashlib.sha256(raw).hexdigest()))
            parts = json.loads(raw)
            group = self.grouped.setdefault(kind, {"train": [], "validation": []})
            for part in group:
                for entry in parts[part]:
                    row = dict(entry, file=str(path.parent / entry["file"]))
                    if "references" in row:
                        row["references"] = [
                            str(path.parent / ref) for ref in row["references"]
                        ]
                    group[part].append(row)
                    if part != "train":
                        continue
                    if kind == "image":
                        count = 1
                    elif kind == "music":
                        count = math.floor(row["seconds"] * 6)
                    else:
                        count = row["used_frames"] // 4
                    start = row.get("start_block", 0)
                    available = count
                    count = row.get("target_blocks", available - start)
                    if (
                        start < 0
                        or count < 1
                        or start + count > available
                        or (kind == "image" and (count, start) != (1, 0))
                    ):
                        raise ValueError(f"invalid target range in {row['file']}")
                    for offset in range(0, count, span):
                        self.chunks.append(
                            (kind, row, start + offset, min(span, count - offset))
                        )
        if image_repeat < 1:
            raise ValueError("image_repeat must be positive")
        images = [c for c in self.chunks if c[0] == "image"]
        self.chunks.extend(images * (image_repeat - 1))
        if not self.chunks:
            raise ValueError("no complete training blocks")
        self.total = sum(c[3] for c in self.chunks)

    @lru_cache(maxsize=2)
    def order(self, epoch):
        order = list(range(len(self.chunks)))
        random.Random(self.seed + epoch).shuffle(order)
        if self.shuffle_sources_after is not None:
            # Preserve all old draws up to the migration cursor, including any partial chunk.
            consumed = self.shuffle_sources_after - epoch * self.total
            first = 0
            while consumed > 0 and first < len(order):
                consumed -= self.chunks[order[first]][3]
                first += 1
            # The shuffled tickets select original media across modalities. On each
            # visit take that source's next unconsumed span in chronological order.
            queues = defaultdict(deque)
            remaining = order[first:]
            for idx in sorted(remaining):
                queues[id(self.chunks[idx][1])].append(idx)
            order[first:] = [queues[id(self.chunks[idx][1])].popleft() for idx in remaining]
        ends, end = [], 0
        for i in order:
            end += self.chunks[i][3]
            ends.append(end)
        return order, ends

    def pack(self, index):
        cursor, remaining = index * self.length, self.length
        while remaining:
            epoch, position = divmod(cursor, self.total)
            order, ends = self.order(epoch)
            i = bisect.bisect_right(ends, position)
            kind, row, start, count = self.chunks[order[i]]
            offset = position - (ends[i - 1] if i else 0)
            take = min(remaining, count - offset)
            yield kind, row, start + offset, take
            remaining -= take
            cursor += take
