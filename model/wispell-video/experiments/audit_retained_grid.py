"""Counterfactual spatial information at trained weights, never a model score.

Give the spatial writer additional analysis coefficients ranked globally
after the normal transmission. The raw 4096, history, noise and all weights
stay fixed. Only 1x is decodable from the actual condition. The separate
rank trial uses a different message with the same coordinate count.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import audit_reconstruction_target
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr
from compare_full_split import estimate
import sparse_heads
import rank_condition


def augmented(received, preselection, count):
    if received.shape != preselection.shape or count < 0:
        raise ValueError("invalid coefficient budget")
    remaining = torch.where(received == 0, preselection.float(), 0.0)
    if count >= remaining[0].numel():
        return received + remaining
    flat = remaining.flatten(1)
    indices = flat.abs().topk(count, sorted=False).indices
    extra = torch.zeros_like(flat).scatter_(1, indices, flat.gather(1, indices))
    return received + extra.reshape_as(received)


def probe(net, item, seed, inputs, *, rank=False):
    kind, info, start, n, *_ = item
    x, refs, wave, valid = inputs
    head = net.visual.head
    video = kind == "video"
    label = ("av" if valid.any() else "silent") if video else kind
    gt = tr.rgb(x[1:] if video else x[:, None])
    with patch.object(
        sparse_heads, "encode_pairs", wraps=sparse_heads.encode_pairs
    ) as encode:
        raw = net.observed(kind, x, wave, valid)[0]
        assert encode.call_count == 1 and raw.shape == (n, 4096)
        dense = encode.call_args.args[0]
    head.ablation, head.steps, head.calls = "two", 2, 0
    if video:
        rec, base, _ = net(x, wave, valid, seed, block_condition=raw, sample=True)
        if label == "av" and not valid.reshape(n, -1).any(-1).all():
            raise ValueError("mixed audio allocation")
    else:
        rec, base = net.reconstruct_image(
            x,
            references=refs,
            block_condition=raw,
            sample=True,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
    assert head.calls == 2
    (ctx, spatial), noise = head.condition, head.start
    del head.condition, head.start, head.final_grid
    head.ablation = None
    h, w = spatial.shape[1:3]
    slots = net.fusion.picture(raw) if label == "av" else raw
    received = sparse_heads.decode_pairs(slots, h, w)
    pairs = 1024 if label == "av" else 2048

    def error(y):
        return float((y.float().clamp(0, 1) - gt).square().sum())

    scores = dict(codec=error(rec), actual=error(base))
    for scale in ("1x", "rank") if rank else ("1x", "2x", "4x", "all"):
        state = ctx
        if scale == "rank":
            # Separate equal-budget diagnostic. Replace both the sparse
            # layout and all raw visual slots; leave the audio untouched.
            code = rank_condition.send(dense, 2 * pairs).bfloat16().float()
            z = rank_condition.receive(code, h, w)
            if label == "av":
                sound = raw.reshape(n, 128, 32)[..., 16:]
                code = torch.cat((code.reshape(n, 128, 16), sound), -1).flatten(1)
            state = (*ctx[:-1], code)
        else:
            extra = dense[0].numel() if scale == "all" else (int(scale[0]) - 1) * pairs
            z = augmented(received, dense, extra)
        if video:
            projection = head.expand(head.writer.proj(z).float()).float()
            projection = projection + ctx[1].repeat(1, 1, 1, 4)
        else:
            projection = F.linear(z, head.image_out.weight.T).float()
        if scale == "1x":
            torch.testing.assert_close(projection, spatial, rtol=0, atol=0)
        pred = head.sample_endpoint_flow((state, projection), noise)
        for name, grid in (("projector", projection), ("two", pred)):
            y = net.visual.decode(grid, *gt.shape[-2:])
            if scale == "1x" and name == "two":
                torch.testing.assert_close(
                    y.clamp(0, 1), base.clamp(0, 1), rtol=0, atol=0
                )
            scores[f"{scale}/{name}"] = error(y)
    row = dict(
        label=label,
        source=info["id"],
        seed=seed,
        start=start,
        pixels=gt.numel(),
        scores=scores,
    )
    if rank:
        row["pixel_sha256"] = audit_reconstruction_target.pixel_digest(y)
    return row


@torch.inference_mode()
def measure(net, args, meta, *, rank=False):
    if not net.trunk.bypass or meta["arm"] not in ("frame_cell", "frame_sparse"):
        raise ValueError("requires plain pair layout and direct condition")
    name = "rank" if rank else "retained"
    path = Path(f"{name}-{meta['arm']}-{meta['step']}.jsonl")
    totals = defaultdict(Counter)
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            with torch.autocast("cuda", torch.bfloat16):
                row = probe(
                    net, item, seed, tr.stage_inputs([xs], "cuda")[0], rank=rank
                )
            print(json.dumps(row, allow_nan=False), file=out)
            t = totals[row["label"]]
            t.update(row["scores"])
            t.update(pixels=row["pixels"], sources=1)
            if i % 96 == 95:
                out.flush()
                print("sources", i + 1, flush=True)
    result = {}
    for label, t in totals.items():
        sources = t.pop("sources")
        pixels = t.pop("pixels")
        result[label] = dict(
            sources=sources, psnr={k: 10 * math.log10(pixels / v) for k, v in t.items()}
        )
    return result


def verify_rank(net, args, meta, reference):
    """Cross-check diagnostic coefficients against the real 4096-D interface."""
    rank_condition.install_rank(net)
    records = [json.loads(line) for line in reference.read_text().splitlines()]

    def key(row):
        return tuple(row[k] for k in ("label", "source", "seed", "start"))

    by_id = {key(row): row for row in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate source or window in rank trial")
    path = Path(f"replay-{meta['arm']}-{meta['step']}.jsonl")
    with path.open("x") as stream:
        result = audit_reconstruction_target.measure(
            net, args, False, stream, 2, hash_pixels=True
        )
    groups = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "visual" not in row:
            continue
        ref = by_id.pop(key(row))
        s = ref["scores"]
        current = row["visual"]
        if (
            current["pixels"] != ref["pixels"]
            or current["error"] != s["rank/two"]
            or row["pixel_sha256"] != ref["pixel_sha256"]
        ):
            raise ValueError(f"rank replay mismatch at {key(row)}")
        groups[row["label"]][row["source"]] = dict(
            base=s["actual"],
            variant=current["error"],
            codec_base=s["codec"],
            codec_variant=current["codec"],
            windows=1,
        )
    if by_id:
        raise ValueError("incomplete rank replay")
    return dict(results=result, paired={k: estimate(v) for k, v in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank", action="store_true")
    mode.add_argument("--verify-rank", type=Path)
    mode.add_argument(
        "--whole-rank", action="store_true", help="Transfer pair weights, no updates"
    )
    flags, rest = parser.parse_known_args()
    model, argv, metadata = load_checkpoint(rest)
    if flags.whole_rank:
        if metadata["arm"] not in ("frame_cell", "frame_sparse"):
            raise ValueError("expected unmodified pair weights for transfer")
        rank_condition.install_rank(model)
        arm = metadata["arm"].removeprefix("frame_")
        output = Path(f"quality-{arm}-to-rank-{metadata['step']}-whole-2.jsonl")
        with output.open("x") as stream:
            result = audit_reconstruction_target.measure(model, argv, True, stream, 2)
    elif flags.verify_rank:
        result = verify_rank(model, argv, metadata, flags.verify_rank)
    else:
        result = measure(model, argv, metadata, rank=flags.rank)
    print(json.dumps(result, allow_nan=False))
