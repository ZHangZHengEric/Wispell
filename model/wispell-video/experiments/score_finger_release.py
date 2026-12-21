"""Score old fingertip color after the hand releases the white leg in the 12 s clip."""

import argparse
import json
from pathlib import Path

import numpy as np


def release_flow(crops):
    """Compare apparent motion on textured skin during release against original-video flow."""
    import cv2

    names = ("original", "codec", "baseline", "delta")
    rgb = {k: crops[k] for k in names}
    gray = {k: [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb[k]] for k in names}
    y, x = np.indices(gray["original"][0].shape, dtype=np.float32)
    vectors = {k: [] for k in names}
    by_pair = []

    def flow(first, second):
        return cv2.calcOpticalFlowFarneback(
            first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

    for frame in range(267, 273):
        i = frame - 212
        red, green, blue = rgb["original"][i].astype(float).transpose(2, 0, 1)
        skin = (
            (x >= 37)
            & (x < 107)
            & (y >= 10)
            & (y < 64)
            & (red > green + 12)
            & (green > blue + 4)
            & (green > 65)
        )
        forward = {k: flow(gray[k][i], gray[k][i + 1]) for k in names}
        target = forward["original"]
        backward = flow(gray["original"][i + 1], gray["original"][i])
        roundtrip = target + cv2.remap(
            backward, x + target[..., 0], y + target[..., 1], cv2.INTER_LINEAR
        )
        dy, dx = np.gradient(gray["original"][i].astype(float))
        good = (
            skin
            & (np.hypot(dx, dy) >= 5)
            & (np.linalg.norm(target, axis=-1) >= 1)
            & (np.linalg.norm(roundtrip, axis=-1) <= 1)
        )
        by_pair.append(int(good.sum()))
        for k in names:
            vectors[k].append(forward[k][good].astype(float))
    if not all(by_pair):
        raise ValueError("missing moving fingertip samples in the original")
    target = np.concatenate(vectors["original"])
    rows = {}
    for k, values in vectors.items():
        v = np.concatenate(values)
        rows[k] = {
            "rms_px_per_frame": float(np.sqrt(np.mean(np.sum(v * v, axis=-1)))),
            "cos": float(
                (v * target).sum() / (np.linalg.norm(v) * np.linalg.norm(target))
            ),
            "endpoint_error_px": float(np.linalg.norm(v - target, axis=-1).mean()),
        }
    return {"counts_per_pair": by_pair, "paths": rows}


def release_selection(original):
    """Identify visible background within the old fingertip footprint from the original."""
    original = original.astype(np.float64, copy=False)
    if original.shape != (68, 144, 144, 3):
        raise ValueError("expected the original 68-frame hand crop")
    old = original[269 - 212]
    background = original[-2:].mean(axis=0)
    y, x = np.indices(old.shape[:2])
    red, green, blue = old.transpose(2, 0, 1)
    footprint = (
        (x >= 45)
        & (x < 82)
        & (y >= 29)
        & (y < 55)
        & (red > green + 12)
        & (green > blue + 4)
        & (green > 65)
        & (np.abs(old - background).mean(-1) >= 20)
    )
    frames = np.arange(273, 280)
    target = original[frames - 212]
    displacement = old - target
    visible = (
        footprint
        & (np.abs(target - background).mean(-1) <= 6)
        & (np.abs(displacement).mean(-1) >= 20)
    )
    return footprint, frames, background, visible, displacement


def score_release(crops):
    # The hand crop starts at recording frame 212. All selection uses the original.
    original = crops["original"].astype(np.float64)
    footprint, frames, background, visible, displacement = release_selection(original)
    target = original[frames - 212]
    old_direction = displacement[visible]
    energy = np.sum(old_direction**2)
    if not visible.any(axis=(1, 2)).all() or energy <= 0:
        raise ValueError("the selected event is missing from the reference")

    def measure(prediction, selection, truth, direction):
        residual = (prediction - truth)[selection]
        projected = (residual * direction).sum(-1)
        denom = (direction**2).sum()
        return {
            "pixels": int(len(residual)),
            "signed_carryover": float(projected.sum() / denom),
            "positive_carryover": float(projected.clip(min=0).sum() / denom),
            "rgb_mae_255": float(np.abs(residual).mean()),
        }

    rows = {}
    previous_target = original[frames - 213]
    changing = np.abs(target.mean(-1) - previous_target.mean(-1)) >= 5
    # Diagnostic only: how much of the remaining trail would recent activity cover?
    all_changes = np.abs(np.diff(original.mean(-1), axis=0)) >= 5
    recent = {
        lookback: np.stack(
            [all_changes[f - 212 - lookback : f - 212].any(0) for f in frames]
        )
        for lookback in (1, 4, 8)
    }
    assert np.array_equal(recent[1], changing)
    # Block starts are absent from the signed RGB term, but appear in pixel weighting.
    within = ((frames - 212) % 4 != 0)[:, None, None]
    exposed_twice = (
        visible & (np.abs(previous_target - background).mean(-1) <= 6) & within
    )
    for name in ("original", "codec", "baseline", "delta"):
        predicted = crops[name][frames - 212].astype(np.float64)
        residual = predicted - target
        prev_residual = crops[name][frames - 213].astype(np.float64) - previous_target
        pos = np.maximum((residual * displacement).sum(axis=-1), 0)
        # Output-space subgradient of sum |e[f+1]-e[f]| on 8-bit saved RGB.
        all_e = (crops[name].astype(np.float64) - original).reshape(17, 4, 144, 144, 3)
        signs = np.sign(np.diff(all_e, axis=1))
        derivative = np.zeros_like(all_e)
        derivative[:, :-1] -= signs
        derivative[:, 1:] += signs
        g = derivative.reshape(original.shape)[frames - 212][visible]
        pixel_sign = np.sign(residual[visible])
        informative = pixel_sign != 0
        product = (g * pixel_sign)[informative]
        rows[name] = {
            "event": measure(predicted, visible, target, old_direction),
            "quiet_share_of_positive_residue": (
                float(pos[visible & ~changing].sum() / pos[visible].sum())
                if pos[visible].sum()
                else None
            ),
            "positive_residue_covered_by_previous_changes": {
                str(k): float(pos[m & visible].sum() / pos[visible].sum())
                if pos[visible].sum()
                else None
                for k, m in recent.items()
            },
            "already_exposed": {
                "pixels": int(exposed_twice.sum()),
                "pixel_mae": float(np.abs(residual[exposed_twice]).mean()),
                "difference_mae": float(
                    np.abs((residual - prev_residual)[exposed_twice]).mean()
                ),
            },
            "output_rgb_gradient_on_wrong_channels": {
                "channels": int(len(product)),
                "toward_gt": float((product > 0).mean()) if len(product) else None,
                "zero": float((product == 0).mean()) if len(product) else None,
                "away_from_gt": float((product < 0).mean()) if len(product) else None,
            },
            "by_frame": {
                int(frame): measure(
                    predicted[i], visible[i], target[i], displacement[i][visible[i]]
                )
                for i, frame in enumerate(frames)
            },
        }
    return {
        "footprint_pixels": int(footprint.sum()),
        "visible_changing": int((visible & changing).sum()),
        "visible_within_changing": int((visible & within & changing).sum()),
        "paths": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--flow", action="store_true")
    args = parser.parse_args()
    with np.load(args.crops) as arrays:
        report = score_release(arrays)
        if args.flow:
            report["apparent_motion"] = release_flow(arrays)
        args.out.write_text(json.dumps(report, indent=2))
