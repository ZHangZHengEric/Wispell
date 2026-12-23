"""Compare two Omni V2 checkpoints on observed images and original video starts."""

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from train_omni_v2 import Config, OmniV2, data


def examples(cfg, steps, limit):
    manifests = [("image", cfg.image), ("music", cfg.music)]
    manifests.extend(("video", v) for v in cfg.video)
    packs = data.MediaPacks(manifests, cfg.length, cfg.span, cfg.seed, cfg.image_repeat)
    packs.shuffle_sources_after = 0
    if packs.digests != cfg.manifests:
        raise ValueError("Manifest contents changed")
    seen = {"image": {}, "video": {}}
    for i in range(steps):
        for kind, row, start, _ in packs.pack(i):
            if kind in seen and start == 0 and not row.get("references"):
                seen[kind].setdefault(row["file"], row)
    rng = random.Random(cfg.seed)
    for kind, source in seen.items():
        rows = list(source.values())
        rng.shuffle(rows)
        print(kind, "unique", len(rows), "selected", min(limit, len(rows)), flush=True)
        for index, row in enumerate(rows[:limit]):
            yield kind, index, row


def load_one(item, edge):
    kind, i, row = item
    entry = data.prepare([(kind, row, 0, 1)])[0][0]
    x, refs, w, valid = data.load_span(entry, edge, "cpu")
    assert not refs
    pixels = x[:, None] if kind == "image" else x[1:]
    if valid is None or not valid.any():
        w = valid = None
    return kind, i, pixels.movedim(-1, 2).float() / 255, w, valid


def model(path):
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    cfg = state["config"]
    net = OmniV2(Config(**cfg["model"]))
    net.load_state_dict(state["model"])
    return net.eval().cuda(), cfg, state["step"]


def metrics(y, x, lp):
    y = y.float().clamp(0, 1)
    err = (y - x).square()
    pad = (0, max(64 - x.shape[-1], 0), 0, max(64 - x.shape[-2], 0))

    def frames(a):
        return F.pad(a.flatten(0, 1), pad, mode="replicate")

    perceptual = lp(frames(y), frames(x), normalize=True).mean()
    return torch.stack(
        (
            -10 * err.mean().clamp_min(1e-15).log10(),
            -10 * err[:, 0].mean().clamp_min(1e-15).log10(),
            perceptual,
        )
    )


def sheet(directory, kind, previews):
    columns = [
        "Input",
        "Codec (shared)",
        "Codec (per layer)",
        "Shared DiT",
        "Per-layer DiT",
    ]
    out = Image.new("RGB", (240 * len(columns), 30 + 192 * len(previews)), "#15171b")
    draw = ImageDraw.Draw(out)
    for col, label in enumerate(columns):
        draw.text((col * 240 + 24, 9), label, fill="white")
    for row, tensors in enumerate(previews):
        for col, tensor in enumerate(tensors):
            rgb = tensor.movedim(0, -1).float().clamp(0, 1).mul(255).round().byte()
            im = Image.fromarray(rgb.cpu().numpy())
            out.paste(
                im,
                (
                    col * 240 + (240 - im.width) // 2,
                    30 + row * 192 + (192 - im.height) // 2,
                ),
            )
    out.save(directory / f"{kind}.png")


def report(rows):
    rng = np.random.default_rng(1981)
    for group in ("image", "video", "video_audio", "silent"):
        subset = [r for r in rows if r["kind"] == group or r["modality"] == group]
        if not subset:
            continue
        for metric in ("psnr", "first_frame_psnr", "lpips", "codec_psnr"):
            if group == "image" and metric == "first_frame_psnr":
                continue
            a, b = np.array([r[metric] for r in subset]).T
            d = b - a
            low, high = np.quantile(
                rng.choice(d, size=(2000, len(d))).mean(1), [0.025, 0.975]
            )
            print(
                group,
                metric,
                len(d),
                "shared, layerwise, delta, CI, win",
                np.round(
                    [
                        a.mean(),
                        b.mean(),
                        d.mean(),
                        low,
                        high,
                        ((-d if metric == "lpips" else d) > 0).mean(),
                    ],
                    5,
                ),
                flush=True,
            )


@torch.inference_mode()
def main(args):
    left, a, steps = model(args.shared)
    right, b, n = model(args.layerwise)
    assert n == steps and a["world"] == 1
    for key in set(a) | set(b):
        if key not in ("params", "layerwise_condition", "model"):
            assert a[key] == b[key], key
    assert b["model"] == dict(a["model"], layerwise_condition=True)
    cfg = SimpleNamespace(**a)
    torch.hub.set_dir(cfg.perceptual_cache)
    lp = data.LPIPS(net="squeeze", verbose=False).cuda().eval()
    cases = list(examples(cfg, steps, args.limit))
    previews = defaultdict(list)
    rows = []
    args.out.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as readers:
        for kind, i, x, wave, valid in readers.map(
            lambda item: load_one(item, cfg.edge), cases
        ):
            x = x.cuda()
            if wave is not None:
                wave, valid = wave.cuda(), valid.cuda()
            frames, size = x.size(1), x.shape[-2:]
            rng = torch.Generator(device="cuda").manual_seed(1000000 * frames + i)
            codecs, samples, scores = [], [], []
            noise = None
            for net in (left, right):
                with torch.autocast("cuda", torch.bfloat16):
                    code, z, _, raw, _ = net.encode(x, wave, valid, return_native=True)
                    direct = net.visual.decode(raw.float(), size)
                    if noise is None:
                        noise = torch.randn(
                            (args.seeds, *z.shape[1:]), device="cuda", generator=rng
                        )
                    # Independent replicas: never supply targets or reference history.
                    _, pred = net.sample(
                        code.expand(args.seeds, -1), size, frames, 2, noise=noise
                    )
                err = (direct.float().clamp(0, 1) - x).square().mean()
                codec = -10 * err.clamp_min(1e-15).log10()
                scores.append(
                    torch.cat((metrics(pred, x.expand_as(pred), lp), codec[None]))
                )
                if i < (6 if kind == "image" else 2):
                    codecs.append(direct[0].cpu())
                    samples.append(pred[0].cpu())
            if codecs:
                for f in range(frames):
                    previews[kind].append(
                        [x[0, f].cpu(), *(y[f] for y in codecs + samples)]
                    )
            modality = (
                kind
                if kind == "image"
                else ("video_audio" if wave is not None else "silent")
            )
            vals = torch.stack(scores, 1).tolist()
            rows.append(
                dict(
                    kind=kind,
                    index=i,
                    modality=modality,
                    psnr=vals[0],
                    first_frame_psnr=vals[1],
                    lpips=vals[2],
                    codec_psnr=vals[3],
                )
            )
            if (i + 1) % 64 == 0:
                print(kind, i + 1, flush=True)
    (args.out / "scores.json").write_text(json.dumps(rows, allow_nan=False))
    for kind, preview in previews.items():
        sheet(args.out, kind, preview)
    report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shared", type=Path)
    p.add_argument("layerwise", type=Path)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
