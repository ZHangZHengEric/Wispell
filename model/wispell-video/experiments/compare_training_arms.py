"""Check the training budget, then compare independently trained media heads."""

import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_native_grid import paired, read


COUNTS = (
    "tokens", "images", "video_blocks", "av_blocks", "music_blocks",
    "valid_audio_samples", "codec_selected_image", "codec_selected_av",
    "codec_selected_silent_video", "codec_selected_music",
    "codec_selected_valid_audio_samples", "visual_t_zero", "visual_t_positive",
)


def config_key(state):
    cfg = state["config"].copy()
    if cfg["trunk_parameters"] or state["step"] != state["packs_seen"]:
        raise ValueError("expected trunk-free training and one pack per update")
    *manifests, trial = cfg["manifests"]
    if trial[0] != "trial":
        raise ValueError("missing trial metadata")
    cfg["manifests"] = [*manifests, trial[2]]
    return cfg


def verify_batches(left, right, step):
    if len(left) != step or len(right) != step:
        raise ValueError("incomplete training records")
    totals = dict.fromkeys(COUNTS, 0)
    for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
        if x["step"] != i or y["step"] != i:
            raise ValueError(f"unexpected update at {i}")
        for key in (*COUNTS, "lr", "audio_lr", "codec_lr"):
            k = "train/" + key
            if x[k] != y[k]:
                raise ValueError(f"unmatched {key} at step {i}")
            if key in totals:
                totals[key] += x[k]
    return totals


def load(folder, step):
    import torch

    name = folder.parent.name
    file = folder / (f"{name}1024.pt" if step == 1024 else f"full{step}.pt")
    state = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    arm = state["config"]["manifests"][-1][1]
    if state["step"] != step or arm != f"frame_{name}":
        raise ValueError("unexpected model or checkpoint")
    paths = list(folder.glob("*/metrics.jsonl"))
    if step > 1024:
        paths = [folder / "Full/metrics.jsonl"]
    else:
        paths = [p for p in paths if p.parent.name.isupper()]
    (log,) = paths
    with log.open() as f:
        rows = [r for r in map(json.loads, f) if 0 < r["step"] <= step]
    mode = "sources" if step in (1024, 4813) else "heads"
    samples = read(folder / f"{mode}-{arm}-{step}-15.jsonl")
    expected = Counter(image=512, av=319, silent=10, music=12)
    if Counter(key[0] for key in samples) != expected:
        raise ValueError("incomplete fixed validation split")
    return config_key(state), rows, samples


def gains(left, right):
    if left.keys() != right.keys():
        raise ValueError("mismatched evaluation windows or seeds")
    out = {}
    for label in ("image", "av", "silent", "music"):
        keys = sorted(k for k in left if k[0] == label)
        if not keys:
            raise ValueError(f"missing {label}")
        modes = [] if label == "music" else ["one", "two", "projector"]
        if label in ("av", "music"):
            modes.append("sound")
        for mode in modes:
            x, y = ([s[k][mode] for k in keys] for s in (left, right))
            reference = "power" if mode == "sound" else "pixels"
            if any(a[reference] != b[reference] for a, b in zip(x, y, strict=True)):
                raise ValueError(f"reference differs for {label} {mode}")
            out[f"{label}/{mode}"] = paired(
                y, x, "music" if mode == "sound" else label
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("variant", type=Path)
    p.add_argument("--step", type=int, default=1024)
    args = p.parse_args()
    a, x, left = load(args.baseline.resolve(), args.step)
    b, y, right = load(args.variant.resolve(), args.step)
    if a != b:
        raise ValueError("training settings or data differ")
    counts = verify_batches(x, y, args.step)
    print(json.dumps(dict(counts=counts, gains=gains(left, right)), allow_nan=False))
