"""Compare DiT fine-grid readouts on paired reconstructions using the same GPU."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build
from run_head_factorial import benchmark, generator, sample
from score_sharp_packet import DisplayCodec


def static_edges(original, reconstructed, bounds):
    """Error and signed gradient agreement at fixed, sharp source edges in one ROI."""
    x, y, right, bottom = bounds
    source = original[:, y:bottom, x:right]
    result = reconstructed[:, y:bottom, x:right]

    def gradients(frames):
        gray = frames.astype(np.float32).mean(-1)
        dx = (gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2]) / 2
        dy = (gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]) / 2
        return np.stack((dx, dy), -1)

    source_grad = gradients(source)
    mean_grad = source_grad.mean(0)
    mask = (np.linalg.norm(mean_grad, axis=-1) >= 20) & (
        np.max(np.linalg.norm(source_grad - mean_grad, axis=-1), axis=0) <= 8
    )
    if not mask.any():
        raise ValueError("no qualifying static source edges")
    gt = source_grad[:, mask]
    diff = (
        result[:, 1:-1, 1:-1].astype(np.float32)[:, mask]
        - source[:, 1:-1, 1:-1][:, mask]
    )
    return dict(
        fixed_pixels=int(mask.sum()),
        frames=len(source),
        psnr_db=10 * math.log10(255**2 / np.square(diff).mean()),
        aligned_gradient=float(
            (gradients(result)[:, mask] * gt).sum() / np.square(gt).sum()
        ),
    )


def write_video(path, frames):
    height, width = frames.shape[1:3]
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-threads",
            "3",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "trunk", "decoder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(args.baseline / "blocks.pt", weights_only=True, mmap=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    decoder = DisplayCodec(args.decoder, "cuda")
    original = clips[0]["frames"][4:].permute(0, 2, 3, 1).numpy()
    report = {}
    for name, arm, readout in (
        ("oldC", "C", "bilinear"),
        ("newC", "C", "subpixel"),
        ("newD", "D", "subpixel"),
        ("oldD", "D", "bilinear"),
    ):
        folder = (args.baseline if readout == "bilinear" else args.candidate) / arm
        checkpoint = torch.load(
            folder / "checkpoint-1024.pt", weights_only=True, mmap=True
        )
        assert checkpoint.get("readout", "bilinear") == readout
        net, _ = build("dit", readout)
        net.load_state_dict(checkpoint["model"])
        del checkpoint
        net.cuda().eval()
        timing = benchmark(net, trunk, decoder, items)
        frames = []
        for index, item in enumerate(items[:17]):
            eps = (
                torch.randn(
                    item[3].shape, generator=generator(7050 + index), device="cuda"
                )
                * 0.5
            )
            out = sample(net, trunk, decoder, item, eps)
            frames.append(
                out.clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
        frames = np.concatenate(frames)
        # Regions selected on the original clip before viewing the candidate.
        report[name] = dict(
            timing=timing,
            tripod=static_edges(original, frames, (45, 124, 301, 442)),
            table=static_edges(original, frames, (350, 425, 782, 550)),
        )
        if readout == "subpixel":
            write_video(args.candidate / f"{name}.mp4", frames)
        print(name, report[name], flush=True)
        del net
    (args.candidate / "static-timing.json").write_text(json.dumps(report, indent=2))
    for i in range(3):
        panels = []
        for folder in (
            args.baseline / "C",
            args.candidate / "C",
            args.baseline / "D",
            args.candidate / "D",
        ):
            with np.load(folder / f"clip-{i}.npz") as z:
                if not panels:
                    panels.extend([z["original"], z["codec"]])
                np.testing.assert_array_equal(z["original"], panels[0])
                np.testing.assert_array_equal(z["codec"], panels[1])
                panels.append(z["frames"])
        rgb = np.concatenate(panels, axis=2)
        writer = cv2.VideoWriter(
            str(args.candidate / f"panel-{i}.avi"),
            cv2.VideoWriter_fourcc(*"FFV1"),
            24,
            (rgb.shape[2], rgb.shape[1]),
        )
        assert writer.isOpened()
        for frame in rgb:
            writer.write(np.ascontiguousarray(frame[:, :, ::-1]))
        writer.release()


if __name__ == "__main__":
    main()
