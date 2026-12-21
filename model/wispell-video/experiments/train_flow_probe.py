"""Compare spatial injection and additive readout on identical frozen features."""

import argparse
import copy
import math
import time
from pathlib import Path

import torch
from cache_flow_probe import model
from head_factorial_models import planes


def read(kind, split, count):
    video = kind == "video"
    directory = Path(f"{kind}-{split}")
    parts = []
    for k in range(0, count, 8 if video else 64):
        path = directory / f"{k:05d}.pt"
        start = time.monotonic()
        while not path.exists():
            if time.monotonic() - start > 180:
                raise TimeoutError(path)
            time.sleep(2)
        part = torch.load(path, map_location="cpu", weights_only=True)
        if split == "train":
            del part["rgb"]
        parts.append(part)
    ids = [i for p in parts for i in p.pop("ids")]
    assert len(ids) == len(set(ids)) == count
    return {key: torch.cat([p[key] for p in parts]).cuda() for key in parts[0]}


def prepare(head, data, arm):
    h, z = data["h"], data["z"]
    if "prev" in data:
        ctx, spatial = head.prepare(h, [data["prev"]])
    else:
        ctx, spatial = head.prepare_image(h, *z.shape[1:3])
    if arm in ("C", "D"):
        # Condition the initial patch features. No base grid at the output.
        patch = head.core.patch
        layout = ctx[1] + torch.nn.functional.conv2d(
            planes(spatial), patch.weight, stride=patch.stride
        )
        ctx = (ctx[0], layout, *ctx[2:])
    return ctx, spatial


def predict(head, cond, arm, state, t):
    ctx, spatial = cond
    raw = head.core(ctx, state, t, torch.zeros_like(state)).float()
    if arm in ("A", "B", "ref"):
        return spatial.float() + 0.2 * raw
    return raw


def objective(head, data, arm):
    z = data["z"].float()
    noise = torch.randn_like(z) * 0.08
    t = torch.rand(len(z), device=z.device)
    cond = prepare(head, data, arm)
    if arm == "A":
        t = ((t - 0.25) / 0.75).clamp_min(0)
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
        ):
            target = predict(head, cond, arm, noise, torch.zeros_like(t))
    else:
        target = z
    u = t[:, None, None, None]
    state = torch.lerp(noise, target, u)
    out = predict(head, cond, arm, state, t)
    diff = out - (z - noise if arm in ("D", "E") else z)
    if arm == "A":
        diff = diff / (1 - u).clamp_min(0.5)
    return diff.square().mean()


def amp():
    return torch.autocast("cuda", torch.bfloat16)


def train(head, pools, arm, a):
    torch.manual_seed(1981)
    rng = torch.Generator(device="cuda").manual_seed(1981)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01, fused=True)
    queues = {k: [] for k in pools}
    meter = []
    now = time.monotonic()
    for step in range(1, a.steps + 1):
        kind = "image" if step % 2 else "video"
        batch = 64 if kind == "image" else 32
        src = pools[kind]
        if not queues[kind]:
            queues[kind] = list(
                torch.randperm(len(src["h"]), device="cuda", generator=rng).split(batch)
            )
        ids = queues[kind].pop()
        data = {k: x[ids] for k, x in src.items()}
        if kind == "image":
            # Pool the last quarter in groups of four, keeping each target.
            h = data["h"]
            h[-16:] = h[-16:].reshape(4, 4, -1).mean(1).repeat_interleave(4, dim=0)
        lr = (
            a.lr
            * min(step / 32, 1)
            * (0.55 + 0.45 * math.cos(math.pi * step / a.steps))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with amp():
            loss = objective(head, data, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
        opt.step()
        meter.append(torch.stack((loss.detach(), norm)))
        if step % 64 == 0 or step == a.steps:
            summary = torch.stack(meter).mean(0).tolist()
            if not all(map(math.isfinite, summary)):
                raise FloatingPointError(summary)
            print(arm, step, summary, round(time.monotonic() - now, 1), flush=True)
            meter = []
        if step in (256, a.steps):
            path = Path(f"{arm}-{step}.pt")
            torch.save(
                dict(head=head.state_dict(), arm=arm, step=step, config=vars(a)),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", default="DCABE")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--videos", type=int, default=1024)
    a = p.parse_args()
    assert set(a.arms) <= set("ABCDE")
    torch.cuda.set_per_process_memory_fraction(0.78)
    net = model()
    init = net.visual.head.cpu()
    del net
    pools = {
        "image": read("image", "train", 4096),
        "video": read("video", "train", a.videos),
    }
    print("loaded", [(k, len(d["h"])) for k, d in pools.items()], flush=True)
    for arm in a.arms:
        head = copy.deepcopy(init).cuda().train().requires_grad_(True)
        train(head, pools, arm, a)
        del head


if __name__ == "__main__":
    main()
