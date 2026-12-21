"""Prepare 16-frame RGB windows, one per source, without frozen representations."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import torch
from cache_flow_probe import load


def sources():
    path = Path(json.loads(Path("train_args.json").read_text())[7])
    splits = json.loads(path.read_text())
    assert not {v["id"] for v in splits["train"]} & {
        v["id"] for v in splits["validation"]
    }
    for split, skip in (("validation", 128), ("train", 1024)):
        rows = splits[split]
        random.Random(1981).shuffle(rows)
        assert min(r["used_frames"] for r in rows) >= 16
        assert len(set(r["id"] for r in rows)) == len(rows)
        for i in range(skip, len(rows), 32):
            chunk = rows[i : i + 32]
            yield (
                Path(f"rgb-{split}/{i:05d}.pt"),
                [(path.parent / r["file"], True) for r in chunk],
                [r["id"] for r in chunk],
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ThreadPoolExecutor(6) as pool:
        for dest, records, ids in sources():
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                continue
            x = torch.stack(list(pool.map(load, records)))
            assert x.shape == (len(ids), 16, 128, 192, 3)
            torch.save(dict(rgb=x, ids=ids), dest.with_suffix(".part"))
            dest.with_suffix(".part").replace(dest)
            print(dest, len(ids), flush=True)
