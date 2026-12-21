"""Check matched pack metadata and summarize gradients and fixed two-step reconstruction."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def read(path, limit):
    data = {}
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["step"] > limit:
                break
            assert all(math.isfinite(v) for v in row.values())
            data[row["step"]] = row
    return data


def summarize(new, old):
    last = max(new)
    assert set(new) == set(range(last + 1)) and set(old) >= set(new)
    matched = (
        "images",
        "music_blocks",
        "video_blocks",
        "av_blocks",
        "valid_audio_samples",
        "codec_samples",
        "visual_t_zero",
        "lr",
        "codec_lr",
        "audio_lr",
    )
    for i in range(1, last + 1):
        for k in matched:
            key = "train/" + k
            if old[i][key] != new[i][key]:
                raise ValueError((i, key, new[i][key], old[i][key]))
    print("matched steps", last, "positions", last * 128)
    print(
        "counts",
        {k: sum(new[i]["train/" + k] for i in range(1, last + 1)) for k in matched[:4]},
    )
    print("median sec", median(new[i]["train/seconds"] for i in range(1, last + 1)))
    fixed = (
        "image/dit_psnr",
        "video/dit_psnr",
        "av/dit_psnr",
        "silent/dit_psnr",
        "video/snr",
        "music/snr",
    )
    print("two step fixed", *fixed)
    for i in sorted(new):
        for label, run in [("B", old), ("spatial", new)]:
            if "fixed_train/video/dit_psnr" in run[i]:
                print(label, i, *[round(run[i]["fixed_train/" + k], 3) for k in fixed])
    print("training endpoints only, distinct time trajectories")
    for label, run in [("B", old), ("spatial", new)]:
        print(
            label,
            last,
            *[
                round(run[last]["train64/" + k], 3)
                for k in (fixed[0], fixed[1], fixed[4], fixed[5])
                if "train64/" + k in run[last]
            ],
        )
    for low, high in [(2, min(last, 128)), (129, last)]:
        group = [
            r for i, r in new.items() if low <= i <= high and "mix/norm_image" in r
        ]
        if not group:
            continue
        print("probes", low, high, len(group))
        for k in sorted({k for r in group for k in r if k.startswith("mix/")}):
            values = [r[k] for r in group if k in r]
            print(
                k,
                len(values),
                format(median(values), ".5g"),
                sum(x < 0 for x in values),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--limit", type=int, default=500)
    a = p.parse_args()
    summarize(read(a.new, a.limit), read(a.old, a.limit))
