"""Compare two scale arms with archived raw B metrics. No baseline training."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


def report(base, step):
    old = base / "residual64/Residual64-B"
    root = base / "scale64"
    out = root / f"comparison-{step}"
    out.mkdir(exist_ok=True)
    records = {}

    def add(group, song, n, mel, snr, weak):
        records[group, int(song), int(n)] = [float(mel), float(snr), float(weak)]

    if step == 10000:
        direct = json.loads((old / "listen-10000/scores.json").read_text())["k64-s0"]
        for j in range(1, 4):
            add("A", j, 0, direct["mel"][j - 1], direct["snr"][j - 1], np.nan)
        for row in csv.DictReader((old / "noise-corr-10000/corr.csv").open()):
            if row["seed"] == "71":
                add(
                    "A",
                    row["song"],
                    row["steps"],
                    row["mel"],
                    row["snr"],
                    row["faint_db"],
                )
    groups = {
        "B": root / "Scale64-B-EMA" / f"scale-{step}",
        "C": root / "Scale64-C-Predict" / f"scale-{step}",
    }
    for group, folder in groups.items():
        for row in csv.DictReader((folder / "metrics.csv").open()):
            add(
                group, row["song"], row["steps"], row["mel"], row["snr"], row["weak_db"]
            )
    with (out / "summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["group", "step", "song", "sampling_steps", "mel", "snr_db", "weak_tf_db"]
        )
        for name in (["A"] if step == 10000 else []) + list(groups):
            for n in (0, 1, 2, 4, 8, 16, 32):
                vals = np.array([records[name, j, n] for j in range(1, 4)])
                for j, v in enumerate(vals):
                    writer.writerow([name, step, j + 1, n, *v])
                writer.writerow([name, step, "avg", n, *vals.mean(0)])
                print(name, n, *[round(float(v), 4) for v in (*vals.mean(0), *vals[1])])

    def wave(path):
        x, sr = sf.read(path)
        assert sr == 24000 and len(x) == 192000 and np.isfinite(x).all()
        return x

    for song in range(1, 4):
        ref = wave(base.parent / "compare20/final" / f"{song}-ref.wav")
        for n in (0, 1, 4, 8, 16, 32):
            tracks = [ref]
            if step == 10000:
                folder = "listen-10000" if n <= 1 else "tau64-10000"
                key = f"k64-s{n}" if n <= 1 else f"100-{n}"
                tracks.append(wave(old / folder / f"{song}-{key}.wav"))
            tracks.extend(wave(f / f"{song}-s{n}.wav") for f in groups.values())
            joined = np.concatenate([np.pad(v, (0, 12000)) for v in tracks])
            sf.write(
                out / f"song{song}-s{n}.wav",
                joined / max(1, np.max(abs(joined)) / 0.99),
                24000,
            )


if __name__ == "__main__":
    report(Path(sys.argv[1]), int(sys.argv[2]))
