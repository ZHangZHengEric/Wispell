"""Score the exact display codec on every held-out block at the DiT input resolution."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from pretrain_visual import read_frames
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def recording(codec, path, frames):
    totals = torch.zeros(5, device="cuda", dtype=torch.float64)
    assert frames % 4 == 0
    for first in range(0, frames, 128):
        rgb = read_frames(
            path, first, min(128, frames - first), native=True, max_edge=1024
        )
        truth = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255
        assert truth.shape[1:] == (3, 576, 1024)
        # The DiT uses cached BF16 grids. Encode the held-out RGB directly here.
        grids = codec.codec.encode_blocks(truth[None])[0][0].bfloat16()
        for z, gt in zip(grids, truth.split(4)):
            out = codec.decode(z[None])
            mse = (out - gt).square().mean(1)
            active = gt.mean(1).diff(dim=0).abs() >= 5 / 255
            totals[0] += mse.sum(dtype=torch.float64)
            totals[1] += mse[1:][active].sum(dtype=torch.float64)
            totals[2] += mse[1:][~active].sum(dtype=torch.float64)
            totals[3] += active.sum()
            totals[4] += active.numel() - active.sum()
    full, moving, stationary, n_motion, n_static = totals.tolist()
    return dict(
        blocks=frames // 4,
        pixels=frames * 576 * 1024,
        full_sse=full,
        moving_sse=moving,
        static_sse=stationary,
        moving_pixels=int(n_motion),
        static_pixels=int(n_static),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "decoder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    train = {r["file"] for r in manifest["train"]}
    records = manifest["validation"]
    assert not train.intersection(r["file"] for r in records)
    assert len(records) == 10 and sum(r["used_frames"] for r in records) == 21600
    args.out.mkdir(exist_ok=True)
    digest = hashlib.sha256(args.decoder.read_bytes()).hexdigest()
    dc = DisplayCodec(args.decoder, "cuda")
    for record in records[args.shard :: args.shards]:
        path = args.manifest.parent / record["file"]
        stats = recording(dc, path, record["used_frames"])
        (args.out / (path.stem + ".json")).write_text(
            json.dumps(dict(source=path.name, decoder_sha256=digest, **stats))
        )
        print(path.stem, stats["blocks"], flush=True)


if __name__ == "__main__":
    main()
