"""Image training set scaling with full or resampled partial aligned conditions."""

import json
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from aligned_image_trial import AlignedMedia
import trial as s

torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.manual_seed(1981)
torch.cuda.set_per_process_memory_fraction(0.33)
torch.set_float32_matmul_precision("high")
n = int(os.environ["SIZE"])
mix = int(os.environ["MASK"])
steps_total = int(os.getenv("STEPS", "1024"))
weighted = int(os.getenv("WEIGHT", "0"))
if steps_total not in (1024, 2048, 4096, 8192) or weighted not in (0, 1):
    raise ValueError()
out = Path(
    f"detail{n}_{mix}"
    if steps_total == 1024 and not weighted
    else f"long{steps_total}_{n}_{mix}_{weighted}"
)
out.mkdir(exist_ok=True)


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


net = AlignedMedia("E").cuda().eval()
ck = torch.load("E256/checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)
assert ck["step"] == 256
net.load_state_dict(ck["model"])
del ck
net.requires_grad_(False)
head = net.visual.head
head.requires_grad_(True)
v = net.visual
trunk = net.trunk


@torch.no_grad()
def isolated(x):
    # One independent image per batch row. One position, no prefix.
    size = x.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    h = (x / size + trunk.modality.weight[0])[:, None]
    angle = trunk.inverse_freq[None] * 0
    h, _ = trunk.depth_reads(h, trunk.layers, (angle.cos(), angle.sin()), None)
    return x + torch.sigmoid(trunk.gate(x)) * (trunk.norm(h[:, 0]) * size - x)


@torch.no_grad()
def data():
    a = json.load(open("../learned-av-cross10-sttd20/args.json"))
    p = Path(a[a.index("--image") + 1])
    rows = json.load(open(p))["train"]
    random.Random(1981).shuffle(rows)
    images = []
    for r in rows[:n] + rows[512:544]:
        with Image.open(p.parent / r["file"]) as im:
            images.append(
                np.asarray(
                    ImageOps.fit(
                        im.convert("RGB"), (128, 128), Image.Resampling.LANCZOS
                    )
                )
            )
    x = torch.tensor(np.stack(images), device="cuda")
    z = torch.cat([v.encode_target_grid(b) for b in x.split(16)]).float()
    code = net.reader.image_in(z).float()
    ref = torch.cat(
        [trunk(i[None], i.new_zeros(1, dtype=torch.long)) for i in code[:8]]
    )
    print("batch difference", float((ref - isolated(code[:8])).abs().max()), flush=True)
    torch.testing.assert_close(ref, isolated(code[:8]), atol=1e-4, rtol=0.001)
    return s.rgb(x[:, None]), z, code


rgb, z, c = data()


def partial(code, kind, rng):
    b = len(code)
    loc = torch.randint(6, (2, b, 1, 1), device="cuda", generator=rng)
    grid = torch.arange(8, device="cuda")
    # Keep 3x3 holes completely inside the grid.
    y, x = loc + 1
    hole = ((grid - x).abs() <= 1) & ((grid[:, None] - y).abs() <= 1)
    cutoff = torch.randint(4, 17, (b, 1, 1, 1), device="cuda", generator=rng)
    band = torch.arange(32, device="cuda")[None, :, None, None] >= cutoff
    hide = ((kind == 1)[:, None, None, None] & hole[:, None]) | (
        (kind == 2)[:, None, None, None] & band
    )
    return isolated(code.masked_fill(hide.flatten(1), 0)), hole


def predict(cond, state, t):
    with torch.autocast("cuda", torch.bfloat16):
        h, base = head.prepare_image(cond, 8, 8)
        y = head.core(h, state, t, torch.zeros_like(state))
    return base.float() + 0.05 * y.float()


@torch.no_grad()
def evaluate(step):
    stats = {}
    saved = {}
    for group, ids in [
        ("shared", torch.arange(32, device="cuda")),
        ("extra", torch.arange(n, n + 32, device="cuda")),
    ]:
        target = rgb[ids]
        for k in range(3):
            cond, hole = partial(c[ids], torch.full_like(ids, k), generator(865))
            pix = hole.repeat_interleave(16, 1).repeat_interleave(16, 2)
            for steps in [2, 8] if step == steps_total else [2]:
                state = (
                    torch.randn(
                        (4, 32, 8, 8, 256), generator=generator(808), device="cuda"
                    ).flatten(0, 1)
                    * 0.08
                )
                for j in range(steps):
                    den = torch.cat(
                        [
                            predict(cond, p, p.new_full((32,), j / steps))
                            for p in state.split(32)
                        ]
                    )
                    state = state + (den - state) / (steps - j)
                y = (
                    torch.cat([v.decode(p, 128, 128) for p in state.split(16)])
                    .float()
                    .clamp(0, 1)
                    .reshape(4, 32, 3, 128, 128)
                )
                err = (y - target).square().mean((0, 2))
                var = y.var(0, unbiased=False).mean(1)
                key = f"{group}_{k}_{steps}"
                stat = dict(
                    psnr=float(-10 * err.mean().log10()),
                    spread=float(255 * var.mean().sqrt()),
                )
                if k == 1:
                    for name, mask in [("hole", pix), ("visible", ~pix)]:
                        stat[name] = float(-10 * err[mask].mean().log10())
                        stat[name + "_spread"] = float(255 * var[mask].mean().sqrt())
                stats[key] = stat
                if group == "shared" and step == steps_total:
                    saved[key] = y[:2, :12]
                    saved["source"] = target[:12]
                    saved["masked"] = target[:12].masked_fill(pix[:12, None], 0)
    (out / f"{step}.json").write_text(json.dumps(stats, indent=2))
    print(step, stats["shared_0_2"], stats["shared_1_2"], flush=True)
    if saved:
        np.savez_compressed(
            out / "samples.npz",
            **{
                k: (y.movedim(-3, -1) * 255).round().byte().cpu().numpy()
                for k, y in saved.items()
            },
        )
        torch.save(head.state_dict(), out / "head.pt")


opt = torch.optim.AdamW(head.parameters(), lr=8e-5, fused=True)
g = generator(1991)
order = torch.cat(
    [
        torch.randperm(n, device="cuda", generator=generator(i + 701))
        for i in range((steps_total * 16) // n)
    ]
).view(-1, 16)
for step, ids in enumerate(order, 1):
    kind = (torch.randint(4, (16,), device="cuda", generator=g) - 1).clamp_min(0) * mix
    cond, hole = partial(c[ids], kind, g)
    t = ((torch.rand(16, generator=g, device="cuda") - 0.25) / 0.75).clamp_min(0)
    eps = torch.randn(z[ids].shape, device="cuda", generator=g) * 0.08
    state = torch.lerp(eps, z[ids], t[:, None, None, None])
    opt.zero_grad(set_to_none=True)
    den = predict(cond, state, t)
    error = (den - z[ids]).square()
    if weighted:
        mask = hole & (kind == 1)[:, None, None]
        weight = 1.0 + 6.0 * mask.float()
        error = error * (weight / weight.mean((1, 2), keepdim=True))[..., None]
    loss = error.mean() * 1000
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.param_groups[0]["lr"] = 8e-5 * min(
        1, step / 32, (steps_total + 32 - step) / 256
    )
    opt.step()
    if step in [128, 512, 1024, 2048, 4096, 6144, steps_total]:
        evaluate(step)
