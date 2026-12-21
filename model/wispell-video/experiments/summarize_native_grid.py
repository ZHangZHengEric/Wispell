"""Matched validation improvements. Positive numbers indicate better reconstructions."""

import argparse
from pathlib import Path
import json
import numpy as np


def read(path):
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    out = {}
    for row in rows:
        k = row["label"], row["seed"], row["start"]
        if k in out:
            raise ValueError(f"duplicate sample {k}")
        out[k] = row
    return out


def paired(a, b, label, seed=2073, repeats=2000):
    """Bootstrap by source, aggregating squared error before conversion to dB."""
    n = len(a)
    assert n == len(b) and n > 0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(repeats, n))
    result = {"n": n}
    keys = ["err"] if label == "music" else ["err", "picture", "lpips", "ms_sttd"]
    if label in ("silent", "av"):
        keys += ["detail_err", "motion_err", "temporal"]
    for key in keys:
        u, v = [np.array([r[key] for r in rows]) for rows in (a, b)]
        db = key.endswith("err")

        def delta(x, y):
            return 10 * np.log10(y / x) if db else 100 * (1 - x / y)

        name = {
            "err": "snr_db" if label == "music" else "psnr_db",
            "detail_err": "detail_db",
            "motion_err": "motion_db",
        }.get(key, key + "_reduction_pct")
        d = delta(u.sum(), v.sum())
        us, vs = u[indices].sum(1), v[indices].sum(1)
        valid = (us > 0) & (vs > 0)
        lo, hi = np.quantile(delta(us[valid], vs[valid]), [0.025, 0.975])
        result[name] = [float(d), float(lo), float(hi), int((u < v).sum())]
    return result


def compare(g, v):
    if g.keys() != v.keys():
        raise ValueError("Unmatched samples")
    results = {}
    for label in sorted(set(k[0] for k in g)):
        keys = sorted(k for k in g if k[0] == label)

        def vals(data, mode):
            return [data[k][mode] for k in keys]

        if label != "music":
            for arm, data in (("G", g), ("V", v)):
                for mode, baseline in (
                    ("two", "no_blocks"),
                    ("two", "no_state"),
                    ("two", "one"),
                    ("eight", "one"),
                    ("sixteen", "eight"),
                ):
                    results[f"{label}/{arm}/{mode}-{baseline}"] = paired(
                        vals(data, mode), vals(data, baseline), label
                    )
            results[f"{label}/V-G/two"] = paired(vals(v, "two"), vals(g, "two"), label)
        if label in ("music", "av"):
            results[f"{label}/V-G/sound"] = paired(
                vals(v, "sound"), vals(g, "sound"), "music"
            )
    return results


def step_gains(rows):
    """Paired changes for each doubling of the number of DiT evaluations."""
    out = {}
    for label in ("image", "av", "silent"):
        group = [rows[k] for k in sorted(rows) if k[0] == label]
        if not group:
            raise ValueError(f"missing {label} samples")
        steps = ("one", "two", "four", "eight", "sixteen")
        for before, after in zip(steps, steps[1:]):
            for r in group:
                if r[before]["pixels"] != r[after]["pixels"]:
                    raise ValueError("different pixel counts across steps")
            out[f"{label}/{after}-{before}"] = paired(
                [r[after] for r in group], [r[before] for r in group], label
            )
    return out


def head_gains(rows):
    """Within-checkpoint counterfactuals. Keep the same encoder, projector and codec."""
    out = {}
    for label in sorted(set(k[0] for k in rows)):
        group = [rows[k] for k in sorted(rows) if k[0] == label]
        if label in ("music", "av"):
            audio = [r["sound"] for r in group]
            slots = [{"err": r["slots_err"]} for r in audio]
            out[f"{label}/sound-slots"] = paired(audio, slots, "music")
        if label == "music":
            continue
        for mode, base in (
            ("one", "projector"),
            ("two", "projector"),
            ("one", "no_blocks_one"),
            ("one", "no_transformer"),
            ("one", "no_local"),
            ("two", "no_blocks"),
            ("two", "one"),
            ("two", "no_state"),
            ("eight", "one"),
            ("sixteen", "one"),
        ):
            if mode in group[0] and base in group[0]:
                out[f"{label}/{mode}-{base}"] = paired(
                    [r[mode] for r in group], [r[base] for r in group], label
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument(
        "--steps", action="store_true", help="Compare adjacent sampling budgets"
    )
    p.add_argument(
        "variant",
        type=Path,
        nargs="?",
        help="Omit for within-checkpoint head ablations",
    )
    args = p.parse_args()
    data = read(args.baseline)
    if args.steps:
        if args.variant:
            p.error("--steps expects a single checkpoint")
        results = step_gains(data)
    else:
        results = compare(data, read(args.variant)) if args.variant else head_gains(data)
    print(json.dumps(results, allow_nan=False))
