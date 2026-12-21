"""Separate correction of the projector error from reversal of local changes.

All measurements are in the trained Codec grid. The step length fitted against
the target is a diagnostic only and must not be used for scoring a model.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch

from audit_grid_subspaces import observe, projections
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr


def statistics(space, errors, mask):
    # p is the error still present after projection. a and b are changes in
    # prediction, not changes in error. b includes interactions with a.
    p, local, full = errors.unbind(1)
    a, b = p - local, local - full
    vectors = torch.stack((p, local, full, a, b, a + b, p - b), 1)
    parts = space.energy(vectors, mask).double().sum(0)
    total = vectors.double().square().sum((0, 2))
    torch.testing.assert_close(parts.sum(1), total, rtol=2e-5, atol=1e-8)
    values = {}
    for key, row in zip(("all", "selected", "other", "outside"), (total, *parts.T)):
        p2, local2, full2, a2, b2, both2, pb2 = row.tolist()
        if p2 == 0 and b2 == 0:
            continue
        values[key] = dict(
            projector=p2,
            local=local2,
            full=full2,
            local_change=a2,
            transformer_change=b2,
            net_change=both2,
            alignment=p2 - pb2,
            reversal=a2 + b2 - both2,
        )
    return values


def summarize(t):
    p, local_error, f = t["projector"], t["local"], t["full"]
    a, b = t["local_change"], t["transformer_change"]
    if min(p, local_error, a, b) <= 0:
        raise ValueError("undefined direction")
    # ||p-a||² - ||p-a-b||² = (2<p,b> - ||b||²) - 2<a,b>.
    direct, reversal = t["alignment"], t["reversal"]
    if abs(direct + reversal - (local_error - f)) > 5e-5 * max(p, local_error, f):
        raise ValueError("inconsistent correction decomposition")
    pb = (direct + b) / 2
    lb = (local_error + b - f) / 2
    return dict(
        cosine_local_transformer=-reversal / (2 * math.sqrt(a * b)),
        cosine_projector_error_transformer=pb / math.sqrt(p * b),
        cosine_local_error_transformer=lb / math.sqrt(local_error * b),
        transformer_scale_optimum=lb / b,
        transformer_reduction_pct=100 * (local_error - f) / local_error,
        best_scale_reduction_pct=100 * lb**2 / (local_error * b),
        transformer_direct_pct=100 * direct / local_error,
        transformer_reversal_pct=100 * reversal / local_error,
        head_reduction_from_projection_pct=100 * (p - f) / p,
    )


@torch.inference_mode()
def measure(net, args, meta):
    head = net.visual.head
    if not net.trunk.bypass or not getattr(head, "pair_image", False):
        raise ValueError("expected a pair or rank head without a time trunk")
    image, video = projections(head)
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    totals = defaultdict(Counter)
    path = Path(f"alignment-{meta['arm']}-{meta['step']}.jsonl")
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            row, errors, mask = observe(
                net, item, seed, tr.stage_inputs([xs], "cuda")[0]
            )
            space = image if row["label"] == "image" else video
            values = statistics(space, errors, mask)
            for k, v in values.items():
                totals[row["label"] + "/" + k].update(v)
            print(json.dumps(dict(**row, terms=values), allow_nan=False), file=out)
            if i % 128 == 127:
                out.flush()
                print("sources", i + 1, flush=True)
    return {key: summarize(t) for key, t in totals.items()}


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    result = measure(net, args, meta)
    print(json.dumps(dict(**meta, results=result), allow_nan=False))
