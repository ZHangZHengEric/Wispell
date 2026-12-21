"""Live 4-layer Micro + spatial endpoint DiT, one independent sequence per clip."""

import json
import random
import time
from pathlib import Path

import torch

from cache_flow_probe import model, live_features, temporal_hidden
from eval_flow_probe import solve, db, rgb
from train_flow_probe import amp, prepare


def raw(split, video):
    args = json.loads(Path("train_args.json").read_text())
    rows = json.loads(Path(args[7 if video else 3]).read_text())[split]
    random.Random(1981).shuffle(rows)
    result = []
    k = 0
    while k < len(rows):
        if video and k >= (1024 if split == "train" else 128):
            folder = "rgb"
        else:
            folder = "video" if video else "image"
        path = Path(f"{folder}-{split}/{k:05d}.pt")
        deadline = time.monotonic() + 300
        while not path.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(path)
            time.sleep(1)
        part = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        n = len(part["ids"])
        assert n > 0 and part["ids"] == [r["id"] for r in rows[k : k + n]]
        result.append(part["rgb"].reshape(n, 16 if video else 1, 128, 192, 3))
        k += n
    return torch.cat(result)


def initial():
    net = model()
    state = torch.load("C-1024.pt", map_location="cpu", mmap=True, weights_only=True)
    assert state["arm"] == "C" and state["step"] == 1024
    net.visual.head.load_state_dict(state["head"])
    for part in [net.visual, net.reader, net.compress, net.trunk]:
        part.requires_grad_(True)
    return net


def conditions(net, d, batch, video):
    obs = d["obs"]
    yield "correct", d["h"]
    # Exchange complete sequences between sources, never frames within one clip.
    yield "swapped", d["h"].reshape(batch, -1, 4096).roll(1, 0).flatten(0, 1)
    yield "bypass", obs.flatten(0, 1)
    if video:
        yield (
            "reset",
            temporal_hidden(net.trunk, obs.reshape(-1, 1, 4096), True).reshape(
                -1, 4096
            ),
        )


@torch.no_grad()
def check_sequence(net, x):
    net.eval()
    d = live_features(net, x, True)
    obs = d["obs"]
    with amp():
        ref = net.trunk(obs[0], torch.ones(4, device=x.device, dtype=torch.long))
        torch.testing.assert_close(d["h"][:4], ref, atol=0.003, rtol=0.03)
        other = obs.clone()
        other[:, 2:] = 0
        changed = temporal_hidden(net.trunk, other, True)
        diff = (changed[:, :2] - d["h"].view_as(obs)[:, :2]).abs().max().item()
        assert diff < 0.0001, diff
        print(
            "MicroTrunk reference error / future leakage",
            float((ref - d["h"][:4]).abs().max()),
            diff,
            flush=True,
        )


@torch.no_grad()
def validate(net, x, video, ns=(1, 2, 4, 8), seed=901):
    net.eval()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    vis = net.visual
    errors = {}
    # Keep at least two independent sources for the shifted control.
    size = 8 if video else 48
    with amp():
        for batch in x.chunk((len(x) + size - 1) // size):
            b = len(batch)
            assert b > 1
            batch = batch.cuda()
            gt = rgb(batch)
            d = live_features(net, batch, video)

            def add(k, z):
                y = vis.decode(z, 128, 192).float().clamp(0, 1)
                e = (y - gt).square().reshape(b, -1).mean(1)
                errors.setdefault(k, []).append(e)

            add("codec", d["z"])
            eps = torch.randn(d["z"].shape, generator=gen, device="cuda") * 0.08
            for variant, h in conditions(net, d, b, video):
                cond = prepare(vis.head, dict(d, h=h), "C")
                for n in ns if variant == "correct" else [8]:
                    add(variant + str(n), solve(vis.head, cond, "C", eps, n))
    return {k: torch.cat(v).float().cpu() for k, v in errors.items()}


def report(net, val, label, ns=(1, 2, 4, 8)):
    for video, x in val.items():
        kind = "video" if video else "image"
        errors = validate(net, x, video, ns)
        record = dict(
            label=label,
            kind=kind,
            sources=len(x),
            psnr={k: float(db(e.mean())) for k, e in errors.items()},
        )
        print(json.dumps(record, allow_nan=False), flush=True)
        torch.save(errors, f"{label}-{kind}-errors.pt")


if __name__ == "__main__":
    net = initial()
    val = {False: raw("validation", False), True: raw("validation", True)}
    check_sequence(net, val[True][:4].cuda())
    report(net, val, "start", (1, 2, 4, 8, 16))
