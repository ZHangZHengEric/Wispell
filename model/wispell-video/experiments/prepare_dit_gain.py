"""Prepare a new directory from the four Wispell training manifests."""
import argparse
import json
from pathlib import Path
from shutil import copyfile


def prepare(destination, sources, cache, stream):
    destination.mkdir(parents=True, exist_ok=False)
    copyfile(
        Path(__file__).with_name("micro4_random.json"), destination / "config.json"
    )
    args = ["--perceptual-cache", str(cache.resolve())]
    for kind, path in zip(("image", "music", "video", "video"), sources, strict=True):
        path = path.resolve()
        if not stream:
            rows = json.loads(path.read_text())["train"][: 4 if kind == "image" else 1]
            for row in rows:
                row["file"] = str(path.parent / row["file"])
                if "references" in row:
                    row["references"] = [
                        str(path.parent / r) for r in row["references"]
                    ]
                row["target_blocks"] = 1 if kind == "image" else 4
                if kind == "video":
                    row["start_block"] = 0
            path = Path(f"{len(args)}.json")
            (destination / path).write_text(json.dumps(dict(train=rows, validation=[])))
        args.extend(["--" + kind, str(path)])
    args.extend(
        [
            "--temporal",
            "--audio-direct-weight",
            "1",
            "--length",
            "128" if stream else "16",
            "--edge",
            "192",
            "--span",
            "4",
            "--steps",
            "4096",
            "--warmup",
            "128",
            "--lr",
            "0.0001",
            "--codec-lr",
            "0.00003",
            "--audio-lr",
            "0.0005",
            "--eval-every",
            "32" if stream else "64",
            "--eval-items",
            "1",
            "--audit-every",
            "0",
            "--seed",
            "1981",
            "--memory-gib",
            "21",
            "--image-codec-loss",
            "rgb_mse",
            "--video-codec-loss",
            "rgb_mse",
            "--shuffle-sources",
            "--prefetch-packs",
            "--read-workers",
            "3",
            "--learned-av",
            "--codec-main-scale",
            "0.02",
            "--image-repeat",
            "8" if stream else "1",
            "--endpoint-loss",
            "picture",
            "--cross-keep",
            "0.1",
            "--spatial-code",
            "--conditional-flow",
            "--no-attention-residuals",
        ]
    )
    (destination / "train_args.json").write_text(json.dumps(args, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "sources",
        nargs=4,
        type=Path,
        help="Image, music, AV and silent video manifests, in that order",
    )
    p.add_argument("--stream", action="store_true")
    prepare(**vars(p.parse_args()))
