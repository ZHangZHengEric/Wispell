"""Paired sequence-local reconstruction probes for an observed-media checkpoint."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from temporal_media import TemporalAVReconstructor
from train_joint_velocity import rgb
from train_mixed_reconstruction import (
    direct_audio_waveform,
    load_span,
    prepare,
    read_music_blocks,
    visual_input,
)


def db(ratio):
    return 10 * math.log10(max(float(ratio), 1e-15))


def sound(net, x, mask, full, q):
    s = net.sound
    x = x.masked_fill(~mask, 0)
    direct = direct_audio_waveform(s, x, mask)
    music = net.reconstruct_music(x)[0]
    patches = x.reshape(-1, 125)
    ideal = ((patches @ q) @ q.T).reshape_as(x) if q is not None else None
    power = x.square().sum()
    if not mask.any() or power < 1e-12:
        return {}
    f = torch.fft.rfft(x.float()).abs().square()
    return dict(
        valid=mask.float().mean().item(),
        level=db(power / mask.sum()),
        high_fraction=(f[:, f.size(1) // 2 :].sum() / f.sum()).item(),
        **{
            k: db(power / (y - x).square().masked_select(mask).sum().clamp_min(1e-15))
            for k, y in [
                ("audio_codec", direct),
                ("audio_full", full),
                ("audio_as_music", music),
                ("audio_projection", ideal),
            ]
            if y is not None
        },
    )


def quality(net, kind, row, seed, q, other=None, sample=None):
    edge = 192
    if kind == "music":
        x = read_music_blocks(row["file"], row.get("start_block", 0), 12).cuda()
        if sample:
            import numpy as np

            np.savez_compressed(
                sample,
                audio=torch.stack(
                    [
                        x,
                        direct_audio_waveform(
                            net.sound, x, torch.ones_like(x, dtype=torch.bool)
                        ),
                        net.reconstruct_music(x)[0],
                    ]
                )
                .float()
                .cpu()
                .numpy(),
            )
        return sound(
            net, x, torch.ones_like(x, dtype=torch.bool), net.reconstruct_music(x)[0], q
        )
    extra = {}
    with torch.autocast("cuda", torch.bfloat16):
        if kind == "image":
            x, refs = visual_input(row, edge, "cuda")
            codec, pred = net.reconstruct_image(
                x,
                references=refs,
                sample=True,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
            gt = rgb(x[:, None])
            z = net.visual.encode_target_grid(x)
            alt, _ = visual_input(other, edge, "cuda")
            wrong = net.trunk(*net.observed("image", alt, None, None))
            swapped = net.visual.sample_image(
                wrong,
                *x.shape[1:3],
                references=refs,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
            extra["wrong"] = db(1 / (swapped.float().clamp(0, 1) - gt).square().mean())
            extra["change_gray"] = float(
                255
                * (swapped.float().clamp(0, 1) - pred.float().clamp(0, 1)).abs().mean()
            )
            extra["mean_rgb"] = db(
                1 / (gt - gt.mean((2, 3), keepdim=True)).square().mean()
            )
        else:
            start = row.get("start_block", 0)
            n = min(12, row.get("target_blocks", row["used_frames"] // 4 - start))
            items, _ = prepare([("video", row, start, n)])
            x, _, wave, mask = load_span(items[0], edge, "cuda")
            assert not x[0].any()
            codec, pred, snd = net(x, wave, mask, seed, sample=True)
            gt = rgb(x[1:])
            z = net.visual.encode(x[1:])
            if snd is not None:
                silent = net(x, wave, torch.zeros_like(mask), seed, sample=True)[1]
                extra["without_audio"] = db(
                    1 / (silent.float().clamp(0, 1) - gt).square().mean()
                )
            extra["first"] = db(
                1 / (pred[:4].float().clamp(0, 1) - gt[:4]).square().mean()
            )
            extra["later"] = db(
                1 / (pred[4:].float().clamp(0, 1) - gt[4:]).square().mean()
            )
        h, w = gt.shape[2:]
        grid = z.permute(0, 3, 1, 2).reshape(len(gt), 256, *z.shape[1:3])
        linear = (
            F.conv_transpose2d(grid, net.visual.synthesis, stride=16).float()[
                :, :, :h, :w
            ]
            + 0.5
        )
    if sample:
        import numpy as np

        arrays = dict(
            rgb=torch.stack([v.float().clamp(0, 1) for v in (gt, codec, pred)])
            .mul(255)
            .round()
            .byte()
            .cpu()
            .numpy()
        )
        if kind == "video" and snd is not None:
            arrays["audio"] = (
                torch.stack([wave, direct_audio_waveform(net.sound, wave, mask), snd])
                .float()
                .cpu()
                .numpy()
            )
        np.savez_compressed(sample, **arrays)
    if kind == "video" and snd is not None:
        extra.update(sound(net, wave, mask, snd.float(), q))
    return {
        **extra,
        **{
            k: db(1 / (v.float().clamp(0, 1) - gt).square().mean())
            for k, v in [("codec", codec), ("full", pred), ("linear", linear)]
        },
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out", type=Path)
    p.add_argument("--manifest-checkpoint")
    p.add_argument("--samples", type=Path)
    p.add_argument("--prior-only", action="store_true")
    args = p.parse_args()
    if args.samples:
        args.samples.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    c = ck["config"]
    if args.manifest_checkpoint:
        c["manifests"] = torch.load(
            args.manifest_checkpoint, map_location="cpu", mmap=True, weights_only=True
        )["config"]["manifests"]
    assert c["edge"] == 192
    if c.get("structured_media"):
        from structured_media import from_config

        net = from_config(c)
    else:
        net = TemporalAVReconstructor(
            attention_residuals=c.get("attention_residuals", False)
        )
    net.load_state_dict(ck["model"])
    if args.prior_only:
        net.visual.head.core.register_forward_hook(
            lambda module, inputs, out: torch.zeros_like(out)
        )
    net.eval().requires_grad_(False).cuda()
    q = (
        None
        if c.get("structured_media")
        else torch.linalg.qr(net.sound.synthesis.weight.float(), mode="reduced").Q
    )
    print(ck["step"])
    for hz in [440, 1000, 3000, 4500, 5500, 6500, 8000, 10000]:
        sine = (
            torch.arange(24000, device="cuda", dtype=torch.float64)
            * 2
            * math.pi
            * hz
            / 24000
        ).sin().float()[None] * 0.1
        estimate = net.sound(sine)[0]
        print(hz, db(sine.square().sum() / (estimate - sine).square().sum()))
    with args.out.open("x") as f:
        for kind, manifest, _ in c["manifests"]:
            path = Path(manifest)
            label = (
                "ikea"
                if "lack-data" in manifest
                else "kinetics"
                if kind == "video"
                else kind
            )
            for part in ("train", "validation"):
                rows = json.loads(path.read_text())[part]
                count = {"image": 32, "ikea": 10, "kinetics": 24, "music": 10}[label]
                ids = [0] + random.Random(1981).sample(range(1, len(rows)), count - 1)
                for pos, i in enumerate(ids):
                    row = rows[i]
                    row = dict(
                        row,
                        file=str(path.parent / row["file"]),
                        references=[
                            str(path.parent / k) for k in row.get("references", [])
                        ],
                    )
                    other = (
                        {"file": str(path.parent / rows[ids[pos - 1]]["file"])}
                        if kind == "image"
                        else None
                    )
                    r = quality(
                        net,
                        kind,
                        row,
                        1981 + i,
                        q,
                        other,
                        args.samples / f"{label}-{pos}"
                        if args.samples and part == "train" and pos < 2
                        else None,
                    )
                    print(
                        json.dumps(
                            dict(step=ck["step"], part=part, kind=label, index=i, **r)
                        ),
                        file=f,
                        flush=True,
                    )
                print(label, part, count)


if __name__ == "__main__":
    main()
