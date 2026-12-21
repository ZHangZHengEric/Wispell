"""Count distinct strong scanline edges independently within each reconstructed hand crop."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from profile_train_edges import luminance


def widths(rgb):
    gray = luminance(rgb)
    detected = []
    for frame in gray:
        for plane in (frame, frame.T):
            # Centre candidates on a slope peak in this image, not on a source coordinate.
            grad = np.diff(plane, axis=1)
            strength = abs(grad)
            y, x = np.where(
                (strength[:, 1:-1] > strength[:, :-2])
                & (strength[:, 1:-1] >= strength[:, 2:])
                & (strength[:, 1:-1] >= 3)
            )
            x = x + 1
            ok = (x >= 10) & (x + 11 < plane.shape[1])
            x = x[ok]
            y = y[ok]
            window = plane[y[:, None], x[:, None] + np.arange(-10, 12)]
            v = window * np.sign(grad[y, x])[:, None]
            lo = v[:, :3].mean(1)
            contrast = v[:, -3:].mean(1) - lo
            ok = (
                (contrast >= 40)
                & (np.ptp(v[:, :3], axis=1) <= 12)
                & (np.ptp(v[:, -3:], axis=1) <= 12)
            )
            ok &= np.abs(np.diff(v, axis=1)).sum(1) <= 1.5 * contrast
            ok &= strength[y, x] >= np.abs(np.diff(v, axis=1)).max(1)
            normalized = (v[ok] - lo[ok, None]) / contrast[ok, None]

            def crossing(level):
                rows = np.arange(len(normalized))
                ids = (normalized >= level).argmax(1).clip(1, normalized.shape[1] - 1)
                a = normalized[rows, ids - 1]
                b = normalized[rows, ids]
                return ids - 1 + np.clip((level - a) / np.maximum(b - a, 1e-5), 0, 1)

            detected.extend(crossing(0.9) - crossing(0.1))
    return np.asarray(detected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = {}
    for label in ("original", "shift8", "codec", "frames"):
        values = []
        density = []
        n = sse = area = 0
        for i in range(3):
            with np.load(args.clips / f"clip-{i}.npz") as f:
                gt = f["original"]
                # Equal-size inner crops avoid invented border pixels in the shifted control.
                v = gt[:, :, 0:-16] if label == "shift8" else f[label][:, :, 8:-8]
                truth = gt[:, :, 8:-8]
                w = widths(v)
                values.extend(w)
                area += np.prod(v.shape[:3])
                density.append(1e4 * np.count_nonzero(w <= 3) / np.prod(v.shape[:3]))
                diff = np.diff(truth.astype(np.float32).mean(-1), axis=0)
                mask = np.abs(diff) >= 5
                mask &= (np.arange(1, len(truth)) % 4 != 0)[:, None, None]
                er = np.square(v[1:].astype(np.float32) - truth[1:]).mean(-1)
                sse += er[mask].sum(dtype=np.float64)
                n += mask.sum()
        w = np.asarray(values)
        results[label] = dict(
            independent_edges=len(w),
            median_width=float(np.median(w)),
            sharp_profiles_per_10k=float(1e4 * (w <= 3).sum() / area),
            by_clip=density,
            moving_hand_db=float(10 * math.log10(255**2 * n / sse)) if sse else None,
        )
    print(json.dumps(results), flush=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
