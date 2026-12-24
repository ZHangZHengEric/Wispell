"""Level-matched comparisons and diagnostics from saved waveforms only."""

from pathlib import Path
import csv
import sys

import numpy as np
import soundfile as sf


def read(path):
    x, rate = sf.read(path)
    assert rate == 24000 and x.shape == (192000,) and np.isfinite(x).all()
    return x


def power(x):
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, 512, mode="reflect"), 1024
    )[::256]
    return abs(np.fft.rfft(frames * np.hanning(1025)[:-1])) ** 2


def db(x):
    return 10 * np.log10(max(x, 1e-16))


def build(base, step):
    old = base / "residual64/Residual64-B"
    root = base / "scale64"
    out = root / f"comparison-{step}"
    out.mkdir(exist_ok=True)
    with (out / "levels.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "song",
                "sampling_steps",
                "group",
                "rms_vs_ref_db",
                "weak_fraction_db",
                "strong_band_error_db",
            ]
        )
        for song in (1, 2, 3):
            x = read(base.parent / f"compare20/final/{song}-ref.wav")
            ref = power(x)
            weak = ref < ref.max() * 1e-6
            strong = ref > ref.max() * 1e-3
            for n in (0, 1, 4, 8, 16, 32):
                waves = {"original": x}
                if step == 10000:
                    folder = "listen-10000" if n <= 1 else "tau64-10000"
                    key = f"k64-s{n}" if n <= 1 else f"100-{n}"
                    waves["A"] = read(old / folder / f"{song}-{key}.wav")
                for name in ("B-EMA", "C-Predict"):
                    waves[name[0]] = read(
                        root / f"Scale64-{name}/scale-{step}/{song}-s{n}.wav"
                    )
                tracks = []
                for group, w in waves.items():
                    factor = np.sqrt(np.mean(x * x) / np.mean(w * w))
                    y = w * factor
                    p = power(y)
                    err = np.mean(
                        abs(10 * np.log10(np.maximum(1e-16, p[strong]) / ref[strong]))
                    )
                    writer.writerow(
                        [
                            song,
                            n,
                            group,
                            -db(factor**2),
                            db(p[weak].sum() / p.sum()),
                            err,
                        ]
                    )
                    tracks.append(np.pad(y, (0, 12000)))
                joined = np.concatenate(tracks)
                sf.write(
                    out / f"matched-{song}-s{n}.wav",
                    joined / max(1, np.max(abs(joined)) / 0.99),
                    24000,
                )


if __name__ == "__main__":
    build(Path(sys.argv[1]), int(sys.argv[2]))
