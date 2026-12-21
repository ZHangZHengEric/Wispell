"""Probe four-frame detail and optionally stress-test seed use on blurred images."""

import json
import math
from pathlib import Path
import argparse
from collections import defaultdict

import torch
from aligned_heads import SPATIAL_ARMS, configure
from torch.nn import functional as F
from audit_spatial_validation import (
    SpatialModel,
    validation_packs,
    register_moe,
    AutoConfig,
    tr,
)


def demean(x):
    return x.float() - x.float().mean(1, keepdim=True)


def compare(stats, k, x, y):
    a, b = demean(x), demean(y)
    stats[k + "/power"] += float(a.square().sum())
    stats[k + "/estimate"] += float(b.square().sum())
    stats[k + "/dot"] += float((a * b).sum())


def summarize(stats):
    scores = {}
    for key in stats:
        if key.endswith("/power"):
            name = key[:-6]
            x, y, xy = [stats[name + "/" + s] for s in ["power", "estimate", "dot"]]
            scores[name + "/cos"] = xy / math.sqrt(max(1e-20, x * y))
            scores[name + "/rms_ratio"] = math.sqrt(y / max(1e-20, x))
            scores[name + "/detail_snr"] = 10 * math.log10(
                x / max(x + y - 2 * xy, 1e-20)
            )
    return scores


def measure_seeds(stats, net, hidden, x, refs, seed, seeds):
    """Replace only the current image's content. Use the same seeds and reference images."""
    gt = tr.rgb(x[:, None])
    h, w = gt.shape[-2:]
    low = F.interpolate(gt, (8, 8), mode="area")
    smooth = F.interpolate(low, (h, w), mode="bilinear", align_corners=False)
    pixels = (255 * smooth.permute(0, 2, 3, 1)).round().to(x.dtype)
    alt, tag = net.observed("image", pixels, None, None)
    assert tag.item() == 0
    # Recompute with a modified current token and the same causal prefix.
    pos, obs, tags, original = hidden
    replaced = obs.clone()
    replaced[pos : pos + 1] = alt
    weak = net.trunk(replaced, tags)[pos : pos + 1]
    head = net.visual.head
    head.steps, head.ablation = 8, None
    for level, condition in [("clear", original), ("blur", weak)]:
        y = (
            net.visual.sample_image(
                condition.expand(seeds, -1),
                h,
                w,
                references=tuple(r.expand(seeds, -1, -1, -1) for r in refs),
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
            .float()
            .clamp(0, 1)
        )
        stats[level + "/err"] += float((y - gt).square().sum()) / seeds
        stats[level + "/var"] += float(y.var(0, unbiased=False).sum())
        stats[level + "/n"] += gt.numel()


@torch.inference_mode()
def measure(net, args, count, seeds=0):
    stats = defaultdict(float)
    for i, spans in enumerate(validation_packs(args, count)):
        items, _ = tr.prepare(spans)
        inputs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            tokens, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, inputs)
                )
            )
            obs, tags = torch.cat(tokens), torch.cat(tags)
            hidden = net.trunk(obs, tags)
            offset = 0
            for (kind, _, _, n, *_), (x, refs, w, m) in zip(items, inputs):
                h = hidden[offset : offset + n]
                seed = 42345 + 128 * i + offset
                if kind == "image" and seeds:
                    measure_seeds(
                        stats, net, (offset, obs, tags, h), x, refs, seed, seeds
                    )
                offset += n
                if kind != "video":
                    continue
                label = "av" if m.any() else "silent"
                z = net.visual.encode(x[1:]).float()
                # Demeaning removes any historical frame repeated four times.
                delta = demean(z.view(*z.shape[:-1], 4, 256).movedim(-2, 1))
                delta = delta.movedim(1, -2).reshape_as(z)
                with torch.autocast("cuda", enabled=False):
                    compressed = torch.nn.functional.linear(
                        delta, net.compress.weight.float()
                    )
                    stats[label + "/detail_in"] += float(delta.square().sum())
                    stats[label + "/detail_out"] += float(compressed.square().sum())
                gt = tr.rgb(x[1:]).unflatten(0, (n, 4))
                for key in ("two", "local"):
                    if key == "local" and not hasattr(
                        net.visual.head, "local_endpoint"
                    ):
                        continue
                    net.visual.head.ablation = key if key == "local" else None
                    net.visual.head.steps = 2 if key == "two" else 1
                    rec, pred, _ = net(x, w, m, seed, sample=True, block_condition=h)
                    compare(
                        stats,
                        label + "/" + key,
                        gt,
                        pred.float().clamp(0, 1).view_as(gt),
                    )
                    if key == "two":
                        compare(
                            stats,
                            label + "/codec",
                            gt,
                            rec.float().clamp(0, 1).view_as(gt),
                        )
        print("pack", i + 1, flush=True)
    out = summarize(stats)
    if seeds:
        for level in ("clear", "blur"):
            n = stats[level + "/n"]
            out[level + "/spread"] = 255 * math.sqrt(stats[level + "/var"] / n)
            out[level + "/psnr"] = 10 * math.log10(n / stats[level + "/err"])
    for label in ("av", "silent"):
        # Compare to a mean over frames, whose singular values all equal 1/2.
        out[label + "/detail_gain"] = math.sqrt(
            stats[label + "/detail_out"] / stats[label + "/detail_in"]
        )
    w = net.compress.weight.float().reshape(256, 4, 256)
    out["compression_nonmean_fraction"] = float(
        demean(w).square().sum() / w.square().sum()
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=8)
    p.add_argument("--seeds", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    register_moe()
    state = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    arm = state["config"]["manifests"][-1][1]
    net = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    if arm not in SPATIAL_ARMS:
        p.error("expected a spatial endpoint checkpoint")
    if arm != "spatial":
        configure(net, arm)
    net.load_state_dict(state["model"])
    out = measure(
        net.requires_grad_(False).eval().cuda(),
        json.loads(Path("train_args.json").read_text()),
        a.packs,
        a.seeds,
    )
    print(
        json.dumps(
            dict(arm=arm, step=state["step"], packs=a.packs, seeds=a.seeds, scores=out),
            allow_nan=False,
        )
    )
