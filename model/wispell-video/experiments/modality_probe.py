"""Compare modality contributions on the shared temporal attention projections."""

from itertools import combinations

import torch


def contributions(full, audio, tags):
    # Tags in TemporalAVReconstructor: image, silent video, AV, music.
    picture = full - audio
    for i, name in enumerate(("image", "silent", "av_picture", "music")):
        mask = tags.eq(i).unsqueeze(-1)
        if mask.any():
            yield name, (full if i == 3 else picture) * mask
    if tags.eq(2).any():
        yield "av_audio", audio * tags.eq(2).unsqueeze(-1)


def probe(trunk, hidden, full, audio, tags):
    weights = [layer.self_attn.o_proj.weight for layer in trunk.body.layers]
    grads = {}
    for name, g in contributions(full, audio, tags):
        grads[name] = torch.autograd.grad(
            hidden, weights, grad_outputs=g, retain_graph=True
        )
    report = {}
    norms = {}
    for name, values in grads.items():
        norms[name] = sum(x.float().square().sum() for x in values).sqrt()
        report["mix/norm_" + name] = norms[name]
    for a, b in combinations(grads, 2):
        denom = norms[a] * norms[b]
        if denom > 0:
            dot = sum((x.float() * y.float()).sum() for x, y in zip(grads[a], grads[b]))
            report["mix/cos_" + a + "_" + b] = dot / denom
    total = [sum(layer) for layer in zip(*grads.values())]
    total_norm = sum(x.square().sum() for x in total).sqrt()
    for name, v in grads.items():
        denom = norms[name] * total_norm
        if denom > 0:
            report["mix/joint_" + name] = (
                sum((x * y).sum() for x, y in zip(v, total)) / denom
            )
    return {k: float(val) for k, val in report.items()}
