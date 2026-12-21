"""Score a proposed single reconstruction loss on paired 12 s checkpoint outputs."""

import argparse
import json
import math
from pathlib import Path

import torch
from audit_hard_pixels import load_head
from fit_dit_clip import (
    DisplayCodec,
    FrozenTrunk,
    advance,
    amp,
    changing_pixels,
    draw,
    hand_region,
    live_inputs,
    one_trunk,
)


def bands(x):
    """Eight orthonormal Haar coefficients per overlapping 2x2x2 RGB neighborhood."""
    for t in (x[1:] + x[:-1], x[1:] - x[:-1]):
        for y in (t[:, :, 1:] + t[:, :, :-1], t[:, :, 1:] - t[:, :, :-1]):
            for v in (y[..., 1:] + y[..., :-1], y[..., 1:] - y[..., :-1]):
                yield v / math.sqrt(8)


def with_previous(x, previous):
    return x if previous is None else torch.cat((previous, x), dim=0)


def scales_from_original(items):
    sums = torch.zeros(8, 3, device="cuda", dtype=torch.float64)
    squares = torch.zeros_like(sums)
    count = 0
    previous = None
    for item in items:
        x = with_previous(item[4].float() / 255, previous)
        previous = x[-1:]
        for b, v in enumerate(bands(x)):
            sums[b] += v.sum((0, 2, 3), dtype=torch.float64)
            squares[b] += v.square().sum((0, 2, 3), dtype=torch.float64)
        count += v.numel() // 3
    return (
        (squares / count - (sums / count).square())
        .mean(1)
        .clamp_min(0)
        .sqrt()
        .clamp_min(2 / 255)
        .float()
    )


def accumulate(totals, x, scales):
    for b, v in enumerate(bands(x)):
        totals[b] += (v.abs() / scales[b]).pow(1.5).sum(dtype=torch.float64)
    return v.numel()


def residual_moments(totals, e, sequence):
    """RGB and half-differences, with global means including true block seams."""
    for k, v in enumerate(
        (e, e.diff(dim=-1) / 2, e.diff(dim=-2) / 2, sequence.diff(dim=0) / 2)
    ):
        totals[k, 0] += v.abs().pow(1.5).sum(dtype=torch.float64)
        totals[k, 1] += v.numel()


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    clips = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    scales = scales_from_original(items)
    # Each patch includes its DC coefficient and preserves energy before normalization.
    example = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 1, 2, 2)
    torch.testing.assert_close(
        sum(v.square().sum() for v in bands(example)), example.square().sum()
    )
    dc = DisplayCodec(a.decoder, "cuda")
    rows = {}
    for folder in [*a.heads, None]:
        name = folder.name if folder else "codec"
        model = load_head(folder / "head.pt") if folder else None
        full = torch.zeros(8, dtype=torch.float64, device="cuda")
        hand = torch.zeros_like(full)
        edge_totals = torch.zeros(3, device="cuda", dtype=torch.float64)
        moments = torch.zeros((4, 2), device="cuda", dtype=torch.float64)
        hand_moments = torch.zeros_like(moments)
        n_full = n_hand = squared_error = 0
        previous = None
        for i, item in enumerate(items):
            gt = item[4].float() / 255
            if folder:
                with amp():
                    cond = model.prepare(hidden[i], item[2])
                rgb = dc.decode(advance(model, cond, draw(item, 7050 + i), 2, 2))
            else:
                rgb = dc.decode(item[3].float())
            e = rgb.float() - gt
            luma_error = 0.2126 * e[:, 0] + 0.7152 * e[:, 1] + 0.0722 * e[:, 2]
            active = changing_pixels(gt, clips[0]["frames"][4 * i + 3].cuda())
            for dim in (-1, -2):
                edge_error = luma_error.diff(dim=dim).abs()
                width = edge_error.shape[dim]
                incident = active.narrow(dim, 0, width) | active.narrow(dim, 1, width)
                edge_totals += (
                    torch.stack(
                        (
                            edge_error.mean(),
                            (edge_error * incident).mean(),
                            incident.float().mean(),
                        )
                    )
                    / 2
                )
            squared_error += e.square().mean(1).sum(dtype=torch.float64).item()
            sequence = with_previous(e, previous)
            previous = e[-1:]
            n_full += accumulate(full, sequence, scales)
            residual_moments(moments, e, sequence)
            if i < 17:
                (ys, xs), _ = hand_region(clips[0], gt)
                n_hand += accumulate(hand, sequence[:, :, ys, xs], scales)
                residual_moments(hand_moments, e[:, :, ys, xs], sequence[:, :, ys, xs])
        score = json.loads(
            ((folder or a.heads[0]) / "scores-1024-7050.json").read_text()
        )
        assert n_full == 287 * 3 * 575 * 1023 and n_hand == 67 * 3 * 143 * 143
        assert (
            abs(
                10 * math.log10(288 * 576 * 1024 / squared_error)
                - score["model_full" if folder else "codec_full"]
            )
            < 1e-5
        )
        rows[name] = dict(
            rgb_and_differences=float((moments[:, 0] / moments[:, 1]).mean()),
            rgb_and_differences_hand=float(
                (hand_moments[:, 0] / hand_moments[:, 1]).mean()
            ),
            full=float((full / n_full).mean()),
            hand_crop=float((hand / n_hand).mean()),
            full_luma_gradient_mae=float(edge_totals[0] / len(items)),
            moving_edge_fraction=float(edge_totals[1] / edge_totals[0]),
            moving_luma_gradient_mae=float(edge_totals[1] / edge_totals[2]),
            other_luma_gradient_mae=float(
                (edge_totals[0] - edge_totals[1]) / (len(items) - edge_totals[2])
            ),
        )
        del model
        print(name, rows[name], flush=True)
    a.out.write_text(
        json.dumps(dict(scales=scales.tolist(), power=1.5, results=rows), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "trunk", "decoder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("heads", type=Path, nargs="+")
    main(p.parse_args())
