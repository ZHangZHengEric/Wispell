"""How much of the trained spatial attention is local or query-dependent?"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr


def spatial_stats(qkv, h, w, bias=None):
    batch, cells, _ = qkv.shape
    if cells != h * w:
        raise ValueError("grid does not match query shape")
    q, k, _ = qkv.view(batch, cells, 3, -1, 64).permute(2, 0, 3, 1, 4)
    with torch.autocast(qkv.device.type, enabled=False):
        logits = (q.float() @ k.float().transpose(-1, -2)) / 8
        if bias is not None:
            logits = logits + bias.float()
        logp = logits.log_softmax(-1)
        p = logp.exp()
        coords = torch.arange(cells, device=qkv.device)
        dist = (
            (coords[:, None] // w - coords // w)
            .abs()
            .maximum((coords[:, None] % w - coords % w).abs())
        )
        local = (dist <= 1).float()
        # Ratio to the number of available neighbors at this grid size.
        flat = local.mean()
        mass = (p * local).sum(-1).mean((0, 2))
        effective = (-(p * logp).sum(-1)).exp().mean((0, 2)) / cells
        sensitivity = (p - p.mean(-2, keepdim=True)).abs().sum(-1).mean((0, 2)) / 2
        return torch.stack((mass, mass / flat, effective, sensitivity), -1)


@contextmanager
def monitor(core, stats):
    hooks = []

    def collect(index):
        def record(module, inputs, output):
            h, w = stats["shape"]
            data = spatial_stats(output, h, w, stats.get("bias"))
            stats["total"][index] += data

        return record

    def before(module, inputs):
        stats["shape"] = inputs[1].shape[1:3]
        if hasattr(module, "spatial_bias"):
            stats["bias"] = module.spatial_bias(*stats["shape"])

    try:
        hooks.append(core.register_forward_pre_hook(before))
        for j, b in enumerate(core.blocks):
            hooks.append(b.space.qkv.register_forward_hook(collect(j)))
        yield
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def measure(net, args, meta):
    assert net.trunk.bypass
    head = net.visual.head
    head.steps = 1
    stat = {
        k: dict(total=torch.zeros(12, 8, 4, device="cuda"), count=0)
        for k in ("av", "image", "silent")
    }
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            kind, info, start, n, *_ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            with (
                torch.autocast("cuda", torch.bfloat16),
                monitor(head.core, stat[label]),
            ):
                h = net.observed(kind, x, w, m)[0]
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
            stat[label]["count"] += 1
            if i % 128 == 127:
                print(i + 1, flush=True)
    report = {}
    path = Path(f"attention-{meta['arm']}-{meta['step']}.json")
    details = {}
    for k, s in stat.items():
        values = s["total"] / s["count"]
        details[k] = values.tolist()
        report[k] = dict(
            count=s["count"],
            avg=values.mean((0, 1)).tolist(),
            best=values.flatten(0, 1).amax(0).tolist(),
            minimum=values.flatten(0, 1).amin(0).tolist(),
        )
    path.write_text(json.dumps(details, allow_nan=False))
    return report


if __name__ == "__main__":
    model, argv, metadata = load_checkpoint()
    print(json.dumps(measure(model, argv, metadata), allow_nan=False))
