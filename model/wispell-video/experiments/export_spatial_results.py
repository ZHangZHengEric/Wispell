"""Export numeric results only. Use in the run directory after validation."""

import argparse
import csv
import json
from pathlib import Path
from summarize_spatial import read, summarize


def tsv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, keys, delimiter="\t", lineterminator="\n", restval="NA"
        )
        writer.writeheader()
        writer.writerows(rows)


def export(new, old, validation, dest):
    summarize(new, old)
    dest.mkdir(exist_ok=True)
    fixed = []
    for label, series in (("gain_B", old), ("spatial", new)):
        for step, row in series.items():
            if "fixed_train/video/dit_psnr" in row:
                fixed.append(
                    dict(
                        model=label,
                        step=step,
                        **{
                            k: v for k, v in row.items() if k.startswith("fixed_train/")
                        },
                    )
                )
    tsv(dest / "spatial-fixed.tsv", fixed)
    tsv(
        dest / "spatial-gradients.tsv",
        [
            dict(
                step=step,
                **{k: v for k, v in row.items() if k.startswith(("mix/", "audit/"))},
            )
            for step, row in new.items()
            if any(k.startswith("mix/") for k in row)
        ],
    )
    tsv(
        dest / "spatial-validation.tsv",
        [
            dict(step=row["step"], packs=row["packs"], **row["scores"])
            for row in validation
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("--dest", type=Path, default=Path("tables"))
    a = p.parse_args()
    validation = []
    for step in (128, 256, 500):
        v = json.loads(Path(f"validate-{step}.log").read_text().splitlines()[-1])
        assert v["step"] == step and v["packs"] == 8
        validation.append(v)
    export(read(Path("C/metrics.jsonl"), 500), read(a.old, 500), validation, a.dest)
