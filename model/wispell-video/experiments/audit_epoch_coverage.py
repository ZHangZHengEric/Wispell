"""Reconcile the formal training manifests, sampler, logs and checkpoint."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch
from packed_media import MediaPacks


def logs(paths, last):
    records = {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                step = r["step"]
                if not step or step > last:
                    continue
                if step in records and records[step] != r:
                    raise ValueError(f"conflicting training metrics for step {step}")
                records[step] = r
    if set(records) != set(range(1, last + 1)):
        raise ValueError("missing training updates")
    return records


def check_audio(packs, discrepant, records):
    from render_media_av import aligned_audio

    def read(example):
        split, idx, r, start, n = example
        _, valid = aligned_audio(Path(r["file"]), start, n)
        flags = valid.reshape(n, -1).any(-1)
        return split, idx, r["id"], int(flags.sum()), n, bool(r.get("has_audio", False))

    check = [
        ("train", i, r, start, n)
        for i in discrepant
        for k, r, start, n in packs.pack(i)
        if k == "video"
    ]
    for r in packs.grouped["video"]["validation"]:
        start = r.get("start_block", 0)
        count = r.get("target_blocks", r["used_frames"] // 4 - start)
        for off in range(0, count, 4):
            check.append(("validation", 0, r, start + off, min(4, count - off)))
    observed = Counter()
    stats = defaultdict(Counter)
    affected = defaultdict(set)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for split, i, source, blocks, n, present in pool.map(read, check):
            stats[split].update(
                windows=1, av=blocks, silent=n - blocks, mixed=int(0 < blocks < n)
            )
            if blocks != present * n:
                affected[split].add(source)
                stats[split]["different_blocks"] += abs(blocks - int(present) * n)
            if split == "train":
                observed[i] += blocks
    for i in discrepant:
        if observed[i] != records[i + 1]["train/av_blocks"]:
            raise ValueError(f"audio replay disagrees with metrics at step {i + 1}")
    for split, v in stats.items():
        v["different_sources"] = len(affected[split])
    return stats


def replay(cfg, records, verify_audio=False):
    manifests = cfg["manifests"][:-1]
    if cfg["world"] != 1 or cfg["time_trunk"] != "none" or cfg["trunk_parameters"] != 0:
        raise ValueError("expected a single-device trunk-free training stream")
    packs = MediaPacks(
        [(kind, path) for kind, path, _ in manifests],
        cfg["length"],
        cfg["span"],
        cfg["seed"],
        cfg["image_repeat"],
    )
    if list(map(tuple, manifests)) != packs.digests:
        raise ValueError("manifest fingerprint mismatch")
    packs.shuffle_sources_after = cfg["shuffle_sources_after"]
    first = math.ceil(packs.total / packs.length)
    if len(records) < first:
        raise ValueError("an entire epoch is required")
    sources = defaultdict(set)
    validation = defaultdict(set)
    for k, rows in packs.grouped.items():
        sources[k].update(r["id"] for r in rows["train"])
        validation[k].update(r["id"] for r in rows["validation"])
        if sources[k] & validation[k]:
            raise ValueError(f"{k} source overlaps validation")
    expected = Counter()
    for kind, row, start, n in packs.chunks:
        for i in range(n):
            expected[kind, row["id"], start + i] += 1
    actual, by_kind, selected, selection_expected = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    remainder = packs.total
    mismatches = []
    for j in range(first):
        count = Counter()
        for kind, row, start, n in packs.pack(j):
            count[kind] += n
            count["tag_av"] += n * int(kind == "video" and row.get("has_audio", False))
            within = min(n, remainder)
            for i in range(within):
                actual[kind, row["id"], start + i] += 1
            remainder -= within
        row = records[j + 1]
        for key, metric in (
            ("image", "images"),
            ("music", "music_blocks"),
            ("video", "video_blocks"),
        ):
            if count[key] != row["train/" + metric]:
                raise ValueError(f"step {j + 1} disagrees with {metric}")
        if not math.isfinite(row["train/loss"]) or row["train/tokens"] != packs.length:
            raise ValueError(f"invalid metrics for step {j + 1}")
        av = row["train/av_blocks"]
        if not 0 <= av <= count["video"]:
            raise ValueError("invalid audio presence")
        if av != count["tag_av"]:
            mismatches.append(j)
        by_kind.update(
            image=count["image"],
            av=av,
            silent_video=count["video"] - av,
            music=count["music"],
        )
        for key in ("image", "av", "silent_video", "music"):
            selected[key] += row["train/codec_selected_" + key]
        selection_expected["all"] += row["train/codec_samples"]
    if remainder or actual != expected:
        raise ValueError(
            "replayed epoch does not cover all requested training positions"
        )
    if sum(selected.values()) != selection_expected["all"]:
        raise ValueError("invalid direct Codec sampling counts")
    return dict(
        steps=first,
        positions=packs.total,
        next_epoch_positions=first * packs.length - packs.total,
        unique_positions=len(actual),
        image_repeat=cfg["image_repeat"],
        sources={k: len(v) for k, v in sources.items()},
        modal_counts=by_kind,
        direct_codec_counts=selected,
        direct_codec_samples=selection_expected["all"],
        audio_tag_mismatch_packs=len(mismatches),
        audio_replay=check_audio(packs, mismatches, records) if verify_audio else None,
        manifest_hashes=[d for _, _, d in manifests],
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path)
    p.add_argument("metrics", nargs="+", type=Path)
    p.add_argument("--check-audio", action="store_true")
    a = p.parse_args()
    ckpt = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)
    if ckpt["step"] != ckpt["packs_seen"]:
        raise ValueError("inconsistent checkpoint cursor")
    report = replay(ckpt["config"], logs(a.metrics, ckpt["step"]), a.check_audio)
    print(json.dumps(report, allow_nan=False))
