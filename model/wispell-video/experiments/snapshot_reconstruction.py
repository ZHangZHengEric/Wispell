"""Read a spatial-full20 run tree without loading checkpoints or using CUDA."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def last_record(path):
    """Only read complete lines. A trainer may still be appending to the file."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        offset = max(0, size - 65536)
        stream.seek(offset)
        lines = stream.read(size - offset).split(b"\n")[:-1]
    if offset:
        lines = lines[1:]
    for line in reversed(lines):
        if line.startswith(b"{"):
            return json.loads(line)
    return None


def inventory(root):
    yield [
        "directory",
        "logged_step",
        "checkpoint_bytes",
        "saved_snapshots",
        "whole_logs",
    ]
    for path in sorted(root.rglob("metrics.jsonl")):
        run = path.parent
        if run.name == "preflight":
            continue
        row = last_record(path)
        ck = run / "checkpoint.pt"
        snapshots = sorted(p.name for p in run.parent.glob("*.pt"))
        logs = sorted(p.name for p in run.parent.glob("whole[0-9]*.log"))
        yield [
            run.relative_to(root),
            row["step"] if row else "-",
            ck.stat().st_size if ck.is_file() else "-",
            ",".join(snapshots) or "-",
            ",".join(logs) or "-",
        ]


# Source, window and position counts in the formal December split.
COVERAGE = {
    "image": (512, 512, 512),
    "av": (319, 4669, 18623),
    "silent": (10, 1355, 5400),
    "music": (12, 4132, 16507),
}


def scores(root):
    header = ["arm", "step"]
    for label in ("image", "av", "silent"):
        header.extend(f"{label}_{metric}" for metric in ("psnr", "codec", "pct"))
    yield header + ["av_snr", "av_codec_snr", "music_snr", "music_codec_snr", "log"]
    for path in sorted(root.glob("paired/*/balanced/whole[0-9]*.log")):
        record = last_record(path)
        if record is None:
            print(f"Missing final report in {path}", file=sys.stderr)
            continue
        arm = "frame_" + path.parents[1].name
        step = int(path.stem.removeprefix("whole"))
        if (record["arm"], record["step"], record["validation"], record["calls"]) != (
            arm,
            step,
            "whole",
            2,
        ):
            raise ValueError(f"Unexpected evaluation in {path}")
        data = record["results"]
        counts = {k: (v["sources"], v["spans"], v["blocks"]) for k, v in data.items()}
        if counts != COVERAGE:
            raise ValueError(f"Unexpected validation split in {path}")
        values = []
        for label in ("image", "av", "silent"):
            d = data[label]
            values.extend([d["psnr"], d["codec"], 100 * d["psnr"] / d["codec"]])
        for label in ("av", "music"):
            values.extend([data[label]["audio_snr"], data[label]["codec_snr"]])
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Non-finite metric in {path}")
        yield [arm, step, *(f"{v:.5f}" for v in values), path.relative_to(root)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path to spatial-full20")
    parser.add_argument(
        "--scores", action="store_true", help="Show complete two-call evaluations"
    )
    args = parser.parse_args()
    if not (args.root / "paired").is_dir():
        parser.error("Expected spatial-full20 with a paired subdirectory")
    rows = scores(args.root) if args.scores else inventory(args.root)
    csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(rows)
