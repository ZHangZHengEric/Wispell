"""Attribute one-call gains across the four residual paths of the visual DiT."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np
import torch

from audit_all_sources import visual_metrics
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr

PARTS = ("space", "time", "history", "ffn")


def muted(module, args, output):
    return torch.zeros_like(output)


@contextmanager
def enabled(blocks, mask):
    """Mask only residual branch outputs. Keep input, convolution and readout."""
    handles = []
    try:
        for block in blocks:
            for j, key in enumerate(PARTS):
                branch = getattr(block, key)
                if branch is not None and not mask & (1 << j):
                    handles.append(branch.register_forward_hook(muted))
        yield
    finally:
        for hook in handles:
            hook.remove()


ROUTES = ("full", "position_only", "content_only", "uniform", "off")


@contextmanager
def routed(core, mode):
    """Keep learned values, removing only query logits, position bias, or both."""
    if mode not in ROUTES:
        raise ValueError("unrecognized intervention")

    def zero_query(module, inputs, qkv):
        q, k, v = qkv.chunk(3, -1)
        return torch.cat((torch.zeros_like(q), k, v), -1)

    hooks = []
    try:
        if mode in ("content_only", "uniform") and hasattr(core, "spatial_bias"):
            hooks.append(core.spatial_bias.register_forward_hook(muted))
        for block in core.blocks:
            if mode in ("position_only", "uniform"):
                hooks.append(block.space.qkv.register_forward_hook(zero_query))
            elif mode == "off":
                hooks.append(block.space.register_forward_hook(muted))
        yield
    finally:
        for h in hooks:
            h.remove()


def contributions(scores):
    """Average marginal dB change over all 24 orderings of the four paths."""
    n = len(PARTS)
    if scores.shape[-1] != 2**n:
        raise ValueError("one score per subset required")
    out = {}
    for i, name in enumerate(PARTS):
        bit = 1 << i
        out[name] = sum(
            (scores[..., m | bit] - scores[..., m])
            / (n * math.comb(n - 1, m.bit_count()))
            for m in range(2**n)
            if not m & bit
        )
    return out


def summarize(rows, spatial=False):
    report = {}
    rng = np.random.default_rng(132)
    for label in ("image", "av", "silent"):
        group = [r for r in rows if r["label"] == label]
        if len({r["source"] for r in group}) != len(group):
            raise ValueError("one row per independent source required")
        bootstrap = rng.multinomial(
            len(group), np.full(len(group), 1 / len(group)), size=2000
        )
        weights = np.vstack((np.ones((1, len(group))), bootstrap))
        for key, power in (
            ("err", "pixels"),
            ("motion_err", "motion_n"),
            ("detail_err", "power"),
        ):
            if label == "image" and key != "err":
                continue
            e = weights @ np.array([r["terms"][key] for r in group])
            p = weights @ np.array([r["terms"][power][0] for r in group])
            if p[0] <= 0:
                raise ValueError("empty group")
            scores = 10 * np.log10(p[:, None].clip(1e-30) / e.clip(1e-30))
            if spatial:
                diff = scores[:, :1] - scores
                report[label + "/" + key] = dict(
                    sources=len(group),
                    full=scores[0, 0],
                    drop={
                        mode: [diff[0, j], *np.quantile(diff[1:, j], [0.025, 0.975])]
                        for j, mode in enumerate(ROUTES)
                        if j
                    },
                )
                continue
            delta = contributions(scores)
            np.testing.assert_allclose(
                sum(delta.values()), scores[:, -1] - scores[:, 0], atol=1e-9
            )
            report[label + "/" + key] = dict(
                sources=len(group),
                without=scores[0, 0],
                full=scores[0, -1],
                parts={
                    k: [v[0], *np.quantile(v[1:], [0.025, 0.975])]
                    for k, v in delta.items()
                },
                drop={
                    k: scores[0, -1] - scores[0, 15 ^ (1 << j)]
                    for j, k in enumerate(PARTS)
                },
            )
    return report


@torch.inference_mode()
def measure(net, args, meta, spatial=False):
    assert net.trunk.bypass
    head = net.visual.head
    assert len(head.core.blocks) == 12 and len(head.core.local) == 4
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    tag = "routing" if spatial else "parts"
    path = Path(f"{tag}-{meta['arm']}-{meta['step']}.jsonl")
    counts = Counter()
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, *_ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            counts[label] += 1
            gt = tr.rgb(x[1:] if video else x[:, None])
            terms = defaultdict(list)
            with torch.autocast("cuda", torch.bfloat16):
                h = net.observed(kind, x, w, m)[0]
                head.ablation, head.steps, head.calls = "two", 2, 0
                if video:
                    net(x, w, m, seed, sample=True, block_condition=h)
                else:
                    net.reconstruct_image(
                        x,
                        references=refs,
                        block_condition=h,
                        sample=True,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                    )
                assert head.calls == 2
                ctx, noise = head.condition, head.start
                del head.condition, head.start, head.final_grid
                head.ablation, head.steps = None, 1
                cache = {}
                for mask in ROUTES if spatial else range(16):
                    # No temporal attention or memory read for a still without references.
                    actual = mask if spatial or video or refs else mask & 9
                    if spatial and not hasattr(head.core, "spatial_bias"):
                        actual = {
                            "content_only": "full",
                            "uniform": "position_only",
                        }.get(mask, mask)
                    if actual not in cache:
                        hook = (
                            routed(head.core, actual)
                            if spatial
                            else enabled(head.core.blocks, actual)
                        )
                        with hook:
                            z = head.sample_endpoint_flow(ctx, noise)
                            y = net.visual.decode(z, *gt.shape[-2:]).float().clamp(0, 1)
                        cache[actual] = visual_metrics(y, gt, None, video, False)
                    for k, v in cache[actual].items():
                        terms[k].append(v)
            row = dict(
                label=label, source=info["id"], seed=seed, start=start, terms=terms
            )
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out)
            if i % 96 == 95:
                print("sources", i + 1, flush=True)
                out.flush()
    if not all(counts.values()) or len(counts) != 3:
        raise ValueError("missing visual inputs")
    return summarize(rows, spatial)


if __name__ == "__main__":
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--spatial", action="store_true")
    opt, rest = flags.parse_known_args()
    model, argv, metadata = load_checkpoint(rest)
    print(json.dumps(measure(model, argv, metadata, opt.spatial), allow_nan=False))
