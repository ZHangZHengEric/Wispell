"""Controlled fixed-rate temporal allocation on a frozen validation codec."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch
from audit_spatial_validation import (
    validation_packs,
    tr,
    SpatialModel,
    register_moe,
    AutoConfig,
)
from probe_temporal_detail import compare, summarize
from spatial_media import bias
from aligned_heads import temporal_matrix


def project(block, matrix, read, write):
    """Same positional prior and number of slots for mean-only and DCT."""
    packed = read @ (block.flatten(1, 2) @ matrix.T)
    assert packed.shape[1:] == (128, len(matrix))
    return ((write @ packed) @ matrix).reshape_as(block)


@torch.inference_mode()
def evaluate(visual, args, count):
    stats = defaultdict(float)
    matrices = {
        name: temporal_matrix(budget).cuda()
        for name, budget in (
            ("mean16", (16, 0, 0, 0)),
            ("dct16", (8, 4, 2, 2)),
            ("mean32", (32, 0, 0, 0)),
            ("dct32", (16, 8, 4, 4)),
        )
    }
    for i, spans in enumerate(validation_packs(args, count)):
        items, _ = tr.prepare(spans)
        for item in items:
            if item[0] != "video":
                continue
            x, _, _, mask = tr.load_span(item, 192, "cuda")
            label = "av" if mask.any() else "silent"
            gt = tr.rgb(x[1:])
            with torch.autocast("cuda", torch.bfloat16):
                z = visual.encode(x[1:]).float()
                prev = visual.encode(x[:-1, -1:]).float().repeat(1, 1, 1, 4)
            prior = bias(*z.shape[1:3], z.device).flatten(0, 1)
            read, write = prior.softmax(-1), prior.T.softmax(-1)
            active = gt.diff(dim=0).abs().mean(1) > 10 / 255
            for name, matrix in matrices.items():
                key = label + "/" + name
                expansion = project(z - prev, matrix, read, write)
                with torch.autocast("cuda", torch.bfloat16):
                    pred = (
                        visual.decode(prev + expansion, *gt.shape[-2:])
                        .float()
                        .clamp(0, 1)
                    )
                err = (pred - gt).square()
                stats[key + "/sse"] += float(err.sum())
                stats[key + "/pixels"] += gt.numel()
                stats[key + "/active_sse"] += float(err[1:].mean(1)[active].sum())
                stats[key + "/active_n"] += float(active.sum())
                compare(
                    stats, key, gt.unflatten(0, (-1, 4)), pred.unflatten(0, (-1, 4))
                )
        print("pack", i + 1, flush=True)
    scores = summarize(stats)
    for label in ("silent", "av"):
        for name in matrices:
            key = label + "/" + name
            for field, power, error in (
                ("psnr", "pixels", "sse"),
                ("motion", "active_n", "active_sse"),
            ):
                scores[key + "/" + field] = 10 * math.log10(
                    stats[key + "/" + power] / stats[key + "/" + error]
                )
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    register_moe()
    state = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    net = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    net.load_state_dict(state["model"])
    scores = evaluate(
        net.visual.eval().requires_grad_(False).cuda(),
        json.loads(Path("train_args.json").read_text()),
        a.packs,
    )
    print(
        json.dumps(
            dict(step=state["step"], packs=a.packs, scores=scores), allow_nan=False
        )
    )
