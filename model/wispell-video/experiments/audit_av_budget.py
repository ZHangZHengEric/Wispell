"""Paired AV capacity diagnostic. Only the ordinary AV branch is a model score."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch

from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr
from compare_full_split import estimate, read


def mute_slots(raw):
    if raw.ndim != 2 or raw.size(1) != 4096:
        raise ValueError("expected one 4096-D condition per block")
    slots = raw.clone().reshape(-1, 128, 32)
    slots[..., 16:] = 0
    return slots.flatten(1)


def messages(net, x, wave, valid):
    n = len(x) - 1
    if not valid.reshape(n, -1).any(-1).all():
        raise ValueError("expected AV blocks only")
    av = net.observed("video", x, wave, valid)[0]
    muted = mute_slots(av)
    torch.testing.assert_close(
        net.fusion.picture(av), net.fusion.picture(muted), rtol=0, atol=0
    )
    if net.fusion.sound(muted).count_nonzero():
        raise ValueError("unexpected audio layout")
    absent = torch.zeros_like(valid)
    long = net.observed("video", x, wave, absent)[0]
    # Repeat both allocations without displacement search or metadata.
    prev = net.visual.encode(x[:-1, -1:])
    delta = net.visual.encode(x[1:]) - prev.repeat(1, 1, 1, 4)
    compact = net.compress(delta).float()
    present = valid.reshape(n, -1).any(-1)
    plain = net.fusion(net.reader(compact, present), net.fusion.sound(av))
    return {
        "av": (av, valid),
        "muted": (muted, valid),
        "visual_only": (long, absent),
        "plain_av": (plain, valid),
        "plain_visual_only": (net.reader(compact, ~present), absent),
    }


def probe(net, item, seed, inputs):
    _, info, start, n, *_ = item
    x, _, wave, valid = inputs
    gt = tr.rgb(x[1:])
    head = net.visual.head
    errors = {}
    moved = {}
    row = dict(
        source=info["id"],
        start=start,
        n=n,
        seed=seed,
        pixels=gt.numel(),
        first_pixels=gt[:4].numel(),
        scores=errors,
        moved=moved,
    )

    def record(name, y):
        err = (y.float().clamp(0, 1) - gt).square()
        errors[name] = [float(e.sum()) for e in (err, err[:4], err[4:])]

    for name, (raw, mask) in messages(net, x, wave, valid).items():
        if raw.shape != (n, 4096):
            raise ValueError("condition budget changed")
        head.ablation, head.steps, head.calls = "two", 2, 0
        rec, y, sound = net(x, wave, mask, seed, block_condition=raw, sample=True)
        if head.calls != 2:
            raise ValueError("expected two calls")
        layout = head.condition[1]
        if name == "av":
            noise, codec, original, audio = head.start, rec, layout, sound
            record("codec", rec)
        else:
            torch.testing.assert_close(head.start, noise, rtol=0, atol=0)
            torch.testing.assert_close(rec, codec, rtol=0, atol=0)
            if name == "muted":
                torch.testing.assert_close(layout, original, rtol=0, atol=0)
            if name == "plain_av":
                torch.testing.assert_close(sound, audio, rtol=0, atol=0)
        moved[name] = (raw[:, 0] < 0).int().tolist()
        record(name, y)
        record(name + "_projector", net.visual.decode(layout, *gt.shape[-2:]))
        del head.condition, head.start, head.final_grid
        head.ablation = None
    return row


def summarize(rows, reference):
    rows = list(rows)
    expected = {k: v["visual"] for k, v in reference.items() if k[0] == "av"}
    totals = defaultdict(Counter)
    for r in rows:
        ref = expected.pop(("av", r["source"], r["start"], r["n"], r["seed"]))
        for i, key in enumerate(("error", "first", "later")):
            if ref[key] != r["scores"]["av"][i]:
                raise ValueError("AV replay differs from normal inference")
        if ref["codec"] != r["scores"]["codec"][0] or ref["pixels"] != r["pixels"]:
            raise ValueError("reference changed")
        s = totals[r["source"]]
        s.update(
            windows=1,
            blocks=r["n"],
            pixels=r["pixels"],
            first=r["first_pixels"],
            later=r["pixels"] - r["first_pixels"],
        )
        for name, flags in r["moved"].items():
            s[name + "_moved"] += sum(flags)
        for name, scores in r["scores"].items():
            for part, value in zip(("pixels", "first", "later"), scores):
                s[name, part] += value
    if expected or not rows:
        raise ValueError("incomplete AV source coverage")
    t = Counter()
    for src in totals.values():
        t.update(src)
    summary = dict(sources=len(totals), blocks=t["blocks"], windows=t["windows"])
    summary["moved"] = {k: t[k + "_moved"] for k in rows[0]["moved"]}
    for part in ("pixels", "first", "later"):
        if not t[part]:
            continue
        values = {k: 10 * math.log10(t[part] / t[k, part]) for k in rows[0]["scores"]}
        pairs = {}
        for left, right in (
            ("av", "muted"),
            ("muted", "visual_only"),
            ("plain_av", "av"),
            ("plain_visual_only", "visual_only"),
            ("av_projector", "av"),
            ("visual_only_projector", "visual_only"),
        ):
            group = {
                k: dict(
                    base=v[left, part],
                    variant=v[right, part],
                    windows=v["windows"],
                    codec_base=v["codec", part],
                    codec_variant=v["codec", part],
                )
                for k, v in totals.items()
            }
            pairs[right + "-" + left] = estimate(group)["gain"]
        summary[part] = dict(psnr=values, gain=pairs)
    return summary


@torch.inference_mode()
def measure(net, args, meta, reference, whole):
    head = net.visual.head
    if not (
        net.trunk.bypass
        and getattr(head, "rank_image", False)
        and hasattr(head, "shift_basis")
        and meta["step"]
    ):
        raise ValueError("expected a trained direct rank-motion checkpoint")
    tag = "whole" if whole else "matched"
    path = Path(f"av-budget-{meta['arm']}-{meta['step']}-{tag}.jsonl")
    draw = (s for s in schedule(args, whole) if s[0][0] == "video")
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for item, seed, xs in prefetch(pool, draw):
            inputs = tr.stage_inputs([xs], "cuda")[0]
            if not inputs[-1].any():
                continue
            with torch.autocast("cuda", torch.bfloat16):
                row = probe(net, item, seed, inputs)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out)
            if len(rows) % 64 == 0:
                out.flush()
                print("AV windows", len(rows), flush=True)
    return summarize(rows, read(reference))


if __name__ == "__main__":
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--reference", type=Path, required=True)
    flags.add_argument("--whole", action="store_true")
    a, rest = flags.parse_known_args()
    net, args, meta = load_checkpoint(rest)
    result = measure(net, args, meta, a.reference, a.whole)
    print(json.dumps(dict(**meta, whole=a.whole, results=result), allow_nan=False))
