"""Pair every held-out window, then resample whole sources, never individual frames."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    rows = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            key = tuple(row[k] for k in ("label", "source", "start", "n", "seed"))
            if key in rows:
                raise ValueError(f"duplicate window {key}")
            rows[key] = row
    return rows


def paired_sources(baseline, variant):
    if not baseline or baseline.keys() != variant.keys():
        raise ValueError("mismatched windows or seeds")
    cases = defaultdict(lambda: defaultdict(Counter))
    for k, a in baseline.items():
        b = variant[k]
        label, src = k[:2]
        for domain, scale in [("visual", "pixels"), ("sound", "power")]:
            if domain not in a and domain not in b:
                continue
            x, y = a[domain], b[domain]
            if x[scale] != y[scale]:
                raise ValueError(f"mismatched reference {k}, {scale}")
            cases[label + "/" + domain][src].update(
                dict(
                    base=x["error"],
                    variant=y["error"],
                    codec_base=x["codec"],
                    codec_variant=y["codec"],
                    reference=x[scale],
                    windows=1,
                )
            )
    return cases


def estimate(group, repeats=2000, seed=2073):
    data = list(group.values())
    n = len(data)
    index = np.random.default_rng(seed).integers(0, n, size=(repeats, n))
    result = dict(sources=n, windows=sum(x["windows"] for x in data))

    def ratio(a, b):
        left, right = (np.array([x[key] for x in data]) for key in (a, b))
        x, y = left[index].sum(1), right[index].sum(1)
        keep = (x > 0) & (y > 0)
        if not keep.any():
            raise ValueError("No positive paired energies")
        point = 10 * np.log10(left.sum() / right.sum())
        low, high = np.quantile(10 * np.log10(x[keep] / y[keep]), [0.025, 0.975])
        return [float(point), float(low), float(high), int((left > right).sum())]

    result.update(
        gain=ratio("base", "variant"),
        codec_change=ratio("codec_base", "codec_variant"),
        versus_codec=ratio("codec_variant", "variant"),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("variant", type=Path)
    args = p.parse_args()
    pairs = paired_sources(read(args.baseline), read(args.variant))
    if set(pairs) != {
        "image/visual",
        "av/visual",
        "silent/visual",
        "av/sound",
        "music/sound",
    }:
        raise ValueError("missing held-out modality")
    print(json.dumps({k: estimate(v) for k, v in pairs.items()}, allow_nan=False))
