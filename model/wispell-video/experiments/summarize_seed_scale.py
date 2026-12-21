"""Compare the RMS distance between two draws with their RMS error to truth."""

import argparse
import json
from pathlib import Path

import numpy as np


def rank(x):
    _, index, count = np.unique(x, return_inverse=True, return_counts=True)
    return (count.cumsum() - (count + 1) / 2)[index]


def scale(rows, seeds):
    if seeds < 2 or not rows:
        raise ValueError("need repeated predictions")
    p, e, n = np.array(
        [[x["power"], x["error"], x["pixels"]] for x in rows], dtype=float
    ).T
    if not np.isfinite([p, e, n]).all() or (n <= 0).any() or (p < 0).any():
        raise ValueError("invalid seed metrics")
    if (p > e * (1 + 1e-5)).any() or e.sum() <= 0:
        raise ValueError("spread exceeds error, or no measurable error")
    # sum_{i != j} ||x_i - x_j||² / (K (K - 1)) = 2K/(K - 1) * Var_K(x).
    pair = 2 * seeds / (seeds - 1) * p
    rng = np.random.default_rng(774)
    index = rng.integers(len(n), size=(2000, len(n)))
    den = e[index].sum(1)
    valid = den > 0
    ratios = np.sqrt(pair[index].sum(1)[valid] / den[valid])
    low, high = np.quantile(ratios, [0.025, 0.975])
    a, b = rank(e / n), rank(pair / n)
    rho = float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None
    return dict(
        sources=len(n),
        pair_rms=255 * np.sqrt(pair.sum() / n.sum()),
        target_rms=255 * np.sqrt(e.sum() / n.sum()),
        ratio=np.sqrt(pair.sum() / e.sum()),
        low95=low, high95=high, spearman=rho,
    )


def report(data, seeds):
    out = {}
    for kind in ("image", "av", "silent"):
        rows = [r for r in data if r["kind"] == kind]
        if len(rows) != len({r["source"] for r in rows}):
            raise ValueError("expected independent sources")
        if any(r["clear"]["pixels"] != r["weak"]["pixels"] for r in rows):
            raise ValueError("different pixel counts")
        for level in ("clear", "weak"):
            out[f"{kind}/{level}"] = scale([r[level] for r in rows], seeds)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    options = parser.parse_args()
    seeds = int(options.records.stem.rsplit("-", 1)[1])
    with options.records.open() as f:
        result = report(list(map(json.loads, f)), seeds)
    print(json.dumps(result, allow_nan=False))
