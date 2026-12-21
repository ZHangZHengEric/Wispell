"""Build 72 contiguous reconstruction targets at 24 fps from the first hand recording."""

import argparse
import json
from pathlib import Path

import torch
from pretrain_visual import read_frames
from prepare_train_grids import packets
from region_codec import RegionCodec
from run_head_factorial import amp
from score_sharp_packet import DisplayCodec


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "old_blocks", "encoder", "stats", "decoder", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    old = torch.load(args.old_blocks, weights_only=True, mmap=True)[0]
    spec = old["spec"]
    (row,) = [
        row
        for row in json.loads(args.manifest.read_text())["train"]
        if Path(row["file"]).name == spec["file"]
    ]
    start = spec["first_frame"]
    count = 4 * 73
    assert start >= 4 and start + count <= row["used_frames"]
    frames = torch.from_numpy(
        read_frames(
            args.manifest.parent / row["file"],
            start - 4,
            count + 4,
            native=True,
            max_edge=1024,
        )
    )
    assert torch.equal(frames[4:76].permute(0, 3, 1, 2), old["frames"])
    dc = DisplayCodec(args.decoder, "cuda")
    en = RegionCodec().cuda().eval()
    en.load_state_dict(torch.load(args.encoder, weights_only=True))
    stats = torch.load(args.stats, weights_only=True, map_location="cpu")
    codes, grids = [], []
    blocks = frames.unflatten(0, (-1, 4))
    for i in range(1, len(blocks), 8):
        rgb = blocks[i - 1 : i + 8].cuda()
        with amp():
            g = (
                dc.codec.encode_blocks(rgb.permute(0, 1, 4, 2, 3).float() / 255)[0][
                    :, 0
                ]
                .contiguous()
                .bfloat16()
            )
            history = dc.codec.decode_blocks(g[:-1, None])[0].clamp(0, 1)
        history = (
            history.float().mul(255).round().byte().permute(0, 1, 3, 4, 2).contiguous()
        )
        grids.append(g[1:].cpu())
        codes.append(packets(en, history, rgb[1:]).cpu().float())
    grids = torch.cat(grids)
    codes = (
        (
            (torch.cat(codes) - stats["mean"].reshape(1, 2048))
            / stats["std"].reshape(1, 2048).clamp_min(1e-6)
        )
        .clamp(-8, 8)
        .bfloat16()
    )
    assert grids.shape == (73, 36, 64, 1024) and codes.shape == (73, 2048)
    gd = (grids[:18].float() - old["grids"].float()).square().mean().sqrt().item()
    cd = (codes[:18].float() - old["packet"].float()).square().mean().sqrt().item()
    print("source", spec, "overlap RMS grids, packets", gd, cd, flush=True)
    assert gd < 0.001 and cd < 0.05, (gd, cd)
    temp = args.out.with_suffix(".tmp")
    torch.save(
        [
            dict(
                frames=frames[4:].permute(0, 3, 1, 2).contiguous(),
                spec=spec,
                grids=grids,
                packet=codes,
            )
        ],
        temp,
    )
    temp.replace(args.out)


if __name__ == "__main__":
    main()
