"""Reload paired heads, verify both seeds and render the same source frames."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from fit_dit_clip import (
    FrozenTrunk,
    DisplayCodec,
    live_inputs,
    one_trunk,
    amp,
    draw,
    advance,
    rgba,
    hand_region,
)
from audit_hard_pixels import load_head
from score_finger_release import score_release
from wispell_video.picture_loss import frame_tail_square


def error_budget(residual, last):
    rows = residual.square().mean(1).flatten(1)
    k = (rows.shape[1] + 99) // 100
    hard = rows.topk(k, sorted=False).values
    worst_loss = 0.5 * (hard.sum(1) / rows.shape[1] + hard.mean(1))
    temporal = residual if last is None else torch.cat((last, residual))
    observations = (
        residual,
        residual.diff(dim=-1) / 2,
        residual.diff(dim=-2) / 2,
        temporal.diff(dim=0) / 2,
    )
    counts = np.array([len(x) for x in observations])
    losses = np.array([float(frame_tail_square(x)) for x in observations])
    return counts, losses * counts, float(worst_loss.sum())


def finger_stats(frames, original):
    region = score_release(
        dict(original=original, codec=frames, baseline=frames, delta=frames)
    )["paths"]["codec"]["event"]
    assert region["pixels"] == 1416
    profile = (
        frames[39, 42:45].astype(float) @ np.array([0.2126, 0.7152, 0.0722])
    ).mean(0)
    return dict(
        gap=float(
            min(profile[50:52].mean(), profile[55:57].mean()) - profile[52:55].min()
        ),
        release_pixels=region["pixels"],
        ghost_pct=100 * region["positive_carryover"],
    )


def panel(frames, names, size, number):
    w, h = size
    rows = math.ceil(len(frames) / 3)
    out = np.full((rows * (h + 30), 3 * w, 3), 24, np.uint8)
    for i, (frame, name) in enumerate(zip(frames, names)):
        x = (i % 3) * w
        y = (i // 3) * (h + 30)
        interp = cv2.INTER_NEAREST if frame.shape[1] < w else cv2.INTER_AREA
        out[y + 30 : y + 30 + h, x : x + w] = cv2.resize(
            frame, (w, h), interpolation=interp
        )
        cv2.putText(
            out,
            name,
            (x + 8, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    if len(frames) % 3:
        cv2.putText(
            out,
            f"source frame {number}",
            ((len(frames) % 3) * w + 8, (rows - 1) * (h + 30) + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return out


def movie(path, shape, fps):
    h, w = shape[:2]
    return subprocess.Popen(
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
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


@torch.inference_mode()
def report(args):
    clips = torch.load(args.clip, mmap=True, weights_only=True, map_location="cpu")
    c = clips[0]
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    hs = [one_trunk(trunk, it) for it in items]
    del trunk
    dc = DisplayCodec(args.decoder, "cuda")
    dirs = [args.root / name for name in args.arms]
    models = [load_head(p / "head.pt") for p in dirs]
    names = ["Input", "Direct codec", *args.arms]
    scores = {}
    args.out.mkdir(exist_ok=True, parents=True)
    full = None
    for seed in (7050, 107050):
        err = np.zeros((len(names) - 1, 2))
        budgets = np.zeros((len(err), 4))
        planes = np.zeros_like(budgets)
        top_loss = np.zeros(len(err))
        previous = [None] * len(err)
        block_error = []
        counts = np.zeros(2, np.int64)
        crops = [[] for _ in names]
        for i, it in enumerate(items):
            gt = it[4].float() / 255
            with amp():
                true_grid = (
                    dc.codec.encode_blocks(gt[None])[0][:, 0].contiguous().bfloat16()
                )
            assert torch.equal(true_grid, it[3])
            preds = [gt, dc.decode(true_grid.float())]
            noise = draw(it, seed + i)
            for m in models:
                with amp():
                    cond = m.prepare(hs[i], it[2])
                preds.append(dc.decode(advance(m, cond, noise, 2, 2)))
            if i < 17:
                (ys, xs), active = hand_region(c, gt)
                counts[1] += int(active.sum())
                for arr, pred in zip(crops, preds):
                    arr.append(rgba(pred[:, :, ys, xs]))
            counts[0] += gt.shape[0] * gt.shape[-1] * gt.shape[-2]
            row = {}
            for j, p in enumerate(preds[1:]):
                residual = p - gt
                n, sums, hard = error_budget(residual, previous[j])
                previous[j] = residual[-1:]
                budgets[j] += sums
                planes[j] += n
                top_loss[j] += hard
                e = residual.square().mean(1)
                err[j, 0] += float(e.sum(dtype=torch.float64))
                row[names[j + 1]] = float(e.mean(dtype=torch.float64))
                if i < 17:
                    err[j, 1] += float(e[1:, ys, xs][active].sum(dtype=torch.float64))
            block_error.append(row)
            if seed == 7050:
                block = [rgba(p) for p in preds]
                for f, frames in enumerate(zip(*block)):
                    frame = panel(frames, names, (448, 252), 212 + 4 * i + f)
                    if full is None:
                        full = movie(args.out / "paired-12s.mp4", frame.shape, 24)
                    full.stdin.write(frame.tobytes())
        assert counts.tolist() == [169869312, 196605]
        if full is not None:
            full.stdin.close()
            assert full.wait() == 0
            full = None
        arrays = [np.concatenate(block) for block in crops]
        (args.out / f"block-mse-{seed}.json").write_text(json.dumps(block_error))
        scores[seed] = {"Input": finger_stats(arrays[0], arrays[0])}
        for j, name in enumerate(names[1:]):
            full_db, hand_db = 10 * np.log10(counts / err[j])
            scores[seed][name] = dict(
                full=full_db, hand=hand_db, **finger_stats(arrays[j + 1], arrays[0])
            )
            assert planes[j].tolist() == [288, 288, 288, 287]
            scores[seed][name].update(
                unified_tail=float((budgets[j] / planes[j]).mean()),
                worst_one_pct_share_rgb_term=float(100 * top_loss[j] / budgets[j, 0]),
            )
            # Each frame has the same valid area, so the mixture can be inverted
            # exactly to recover the raw RMSE inside and outside the worst 1%.
            pixels_per_frame = gt.shape[-1] * gt.shape[-2]
            frac = math.ceil(pixels_per_frame / 100) / pixels_per_frame
            mse = err[j, 0] / counts[0]
            share = top_loss[j] / budgets[j, 0]
            hard_mse = mse * share / (1 + frac - share)
            scores[seed][name].update(
                worst_one_pct_rgb_rmse_255=255 * math.sqrt(hard_mse),
                other_rgb_rmse_255=255
                * math.sqrt((mse - frac * hard_mse) / (1 - frac)),
            )
            if j > 0:
                directory = dirs[j - 1]
                cfg = json.loads((directory / "config.json").read_text())
                steps = cfg["updates"]
                logged = json.loads(
                    (directory / f"scores-{steps}-{seed}.json").read_text()
                )
                assert (
                    max(
                        abs(full_db - logged["model_full"]),
                        abs(hand_db - logged["model_hand"]),
                    )
                    < 1e-5
                )
                if seed == 7050:
                    with np.load(directory / f"samples-{steps}.npz") as saved:
                        for k, index in (
                            ("original", 0),
                            ("codec", 1),
                            ("model", j + 1),
                        ):
                            assert np.array_equal(saved[k], arrays[index])
        if seed == 7050:
            slow = None
            for i in range(68):
                number = 212 + i
                frame = panel(
                    [a[i, 15:65, 32:104] for a in arrays], names, (288, 200), number
                )
                if number in (251, 273, 277):
                    assert cv2.imwrite(
                        str(args.out / f"frame-{number}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    )
                if number >= 263:
                    if slow is None:
                        slow = movie(args.out / "release-slow.mp4", frame.shape, 6)
                    slow.stdin.write(frame.tobytes())
            slow.stdin.close()
            assert slow.wait() == 0
    (args.out / "metrics.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("clip", "trunk", "decoder", "root", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("arms", nargs="+")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    report(p.parse_args())
