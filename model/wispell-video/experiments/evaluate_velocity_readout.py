"""Compare the trained velocity bypass and Euler step counts on paired train blocks."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from compare_dit_readout import static_edges, write_video
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build, count
from profile_train_edges import luminance, measure, select_edges
from run_head_factorial import benchmark, generator, sample
from score_sharp_packet import DisplayCodec


def rgb8(image):
    return image.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.inference_mode()
def evaluate(
    net, steps, trunk, decoder, clips, items, frames_from_control, dest, label
):
    total_sse = 0.0
    total_pixels = 0
    widths, found = [], []
    per_clip = []
    for i, clip in enumerate(clips):
        coords = clip["spec"]["relative_box"]
        x, y, r, b = (round(v * k) for v, k in zip(coords, (1024, 576, 1024, 576)))
        hand, full = [], []
        sse, n = 0.0, 0
        for j in range(17):
            index = 17 * i + j
            item = items[index]
            eps = (
                torch.randn(
                    item[3].shape, generator=generator(7050 + index), device="cuda"
                )
                * 0.5
            )
            image = sample(net, trunk, decoder, item, eps, steps)
            roi = image[:, :, y:b, x:r]
            target = item[4][:, :, y:b, x:r].float() / 255
            moving = target.mean(1).diff(dim=0).abs() >= 5 / 255
            n += int(moving.sum())
            sse += (roi - target).square().mean(1)[1:][moving].double().sum().item()
            hand.append(rgb8(roi))
            if i == 0:
                full.append(rgb8(image))
        hand = np.concatenate(hand)
        source = clip["frames"][4:, :, y:b, x:r].permute(0, 2, 3, 1).numpy()
        w, _, _, hits = measure(luminance(hand), select_edges(source))
        widths.extend(w)
        found.extend(hits)
        per_clip.append(10 * math.log10(n / sse))
        total_sse += sse
        total_pixels += n
        if label == "baseline2":
            with np.load(frames_from_control / f"clip-{i}.npz") as old:
                np.testing.assert_array_equal(old["original"], source)
                # The stored reference was measured on the training GPU.
                assert np.abs(old["frames"].astype(np.int16) - hand).mean() < 0.05
        if i == 0:
            full = np.concatenate(full)
            original = clip["frames"][4:].permute(0, 2, 3, 1).numpy()
            tripod = static_edges(original, full, (45, 124, 301, 442))
            np.savez_compressed(
                dest / f"{label}.npz", hand=hand, tripod=full[:, 194:314, 56:206]
            )
            if steps == 2:
                write_video(dest / f"{label}.mp4", full)
    assert total_pixels == 536220
    return dict(
        hand_db=10 * math.log10(total_pixels / total_sse),
        hand_pixels=total_pixels,
        clip_hand_db=per_clip,
        width=float(np.median(widths)),
        recovery=float(np.mean(found)),
        tripod=tripod,
        parameters=count(net),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("blocks", "baseline", "candidate", "trunk", "decoder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True)
    clips = torch.load(args.blocks, map_location="cpu", weights_only=True, mmap=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    decoder = DisplayCodec(args.decoder, "cuda")
    original = clips[0]["frames"][4:].permute(0, 2, 3, 1).numpy()
    codec = np.concatenate([rgb8(decoder.decode(item[3])) for item in items[:17]])
    x, y, r, b = (
        round(v * k)
        for v, k in zip(clips[0]["spec"]["relative_box"], (1024, 576, 1024, 576))
    )
    for name, frames in (("source", original), ("codec", codec)):
        np.savez_compressed(
            args.out / f"{name}.npz",
            hand=frames[:, y:b, x:r],
            tripod=frames[:, 194:314, 56:206],
        )
    report = {}
    for tag, folder, readout, step_counts in (
        ("baseline", args.baseline, "subpixel", (2,)),
        ("direct", args.candidate, "direct_velocity", (2, 1, 4, 8)),
    ):
        ck = torch.load(
            folder / "checkpoint-1024.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        assert ck["step"] == 1024 and ck["arm"] == "D" and ck["readout"] == readout
        net, _ = build("dit", readout)
        net.load_state_dict(ck["model"])
        del ck
        net.cuda().eval()
        for steps in step_counts:
            label = f"{tag}{steps}"
            timing = benchmark(net, trunk, decoder, items, steps)
            values = evaluate(
                net, steps, trunk, decoder, clips, items, args.baseline, args.out, label
            )
            if steps == 2:
                previous = json.loads((folder / "metrics.json").read_text())
                assert abs(values["hand_db"] - previous["hand_db"]) < 0.005
            report[label] = dict(**values, timing=timing, steps=steps)
            print(label, report[label], flush=True)
            (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
        del net


if __name__ == "__main__":
    main()
