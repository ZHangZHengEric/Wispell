"""Branch a frame_balanced checkpoint into a new output directory. No tensor edits."""

import argparse
from pathlib import Path
import torch
from train_velocity_picture import atomic_save


def fork(source, dest, expected_step):
    ck = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    if ck["step"] != expected_step or not ck["optimizer"]["state"]:
        raise ValueError("Unexpected source step or missing optimizer")
    entries = ck["config"]["manifests"]
    kind, arm, digest = entries[-1]
    if (kind, arm) != ("trial", "frame_balanced"):
        raise ValueError("Expected a frame_balanced trial")
    entries[-1] = (kind, "frame_velocity", digest)
    dest.mkdir(exist_ok=False)
    atomic_save(ck, dest / "checkpoint.pt")
    print("branched", source, expected_step, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--step", type=int, default=128)
    a = p.parse_args()
    fork(a.source, a.dest, a.step)
