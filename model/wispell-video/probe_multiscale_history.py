"""Matched reconstruction probe on cached four-step outputs from train_reconstruction."""

import argparse
import json
import math
import time
from pathlib import Path

import av
import torch
from torch import nn
from torch.nn import functional as F

from wispell_video.motion_decoder import GridDetailDecoder
from wispell_video.reconstruction import OverlapRepair


def descriptors(z):
    # One low-resolution RGB descriptor per spatial cell, from its 16x16 pixels.
    rgb = (z.float() @ BASIS).reshape(-1, 3, 16, 16)
    return F.normalize(F.avg_pool2d(rgb, 4).flatten(1), dim=-1).half()


def shortlist(query, past):
    """Global search over regions, including all earlier frames; then within-region matches."""
    frames, h, w, c = past.shape
    q = descriptors(query.reshape(-1, c))
    keys = descriptors(past.reshape(-1, c)).reshape(frames, h, w, -1)
    tiles = F.avg_pool2d(keys.permute(0, 3, 1, 2), 4, 4, ceil_mode=True)
    rows, cols = tiles.shape[-2:]
    regions = F.normalize(tiles.permute(0, 2, 3, 1).reshape(-1, q.shape[-1]), dim=-1)
    delta = torch.arange(16, device=q.device)
    selected = []
    for group in q.split(512):
        region = (group @ regions.T).topk(2).indices
        frame = region // (rows * cols)
        y, x = (region // cols % rows) * 4, region % cols * 4
        ys = (y[..., None] + delta // 4).clamp_max(h - 1)
        xs = (x[..., None] + delta % 4).clamp_max(w - 1)
        ids = ((frame[..., None] * h + ys) * w + xs).flatten(1)
        scores = (group[:, None] * keys.reshape(-1, q.shape[-1])[ids]).sum(-1)
        selected.append(ids.gather(1, scores.topk(3).indices))
    return torch.cat(selected).reshape(*query.shape[:-1], 3)


class DetailRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(256, 32)
        self.key = nn.Linear(256, 32)
        self.grid_out = nn.Linear(256, 256)
        self.sub_query = nn.Conv2d(32, 16, 1)
        self.sub_key = nn.Linear(48, 16)
        self.sub_out = nn.Linear(48, 32)
        for layer in (self.grid_out, self.sub_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, grid, past, indices, repair, mode):
        f, h, w, c = grid.shape
        # The control sees only the current prediction. All arms have the same
        # two trainable output projections, optimization budget, and initialization.
        read = grid
        use_history = indices is not None and mode != "coarse"
        if use_history:
            values = past.reshape(-1, c)[indices]
            scores = (
                F.normalize(self.query(grid), dim=-1)[..., None, :]
                * F.normalize(self.key(values), dim=-1)
            ).sum(-1)
            read = (F.softmax(5 * scores, dim=-1)[..., None] * values).sum(-2)
        z = grid + self.grid_out(read)
        latent = z.permute(0, 3, 1, 2).contiguous()
        rgb = F.conv_transpose2d(latent, BASIS.reshape(256, 3, 16, 16), stride=16) + 0.5
        # Split the actual trained decoder at its first PixelShuffle.
        native = repair.grid_detail
        middle = native.features[:6](latent)
        base = repair(latent, rgb)
        # Current-only subcell features serve as the capacity-matched control.
        sub = F.pixel_unshuffle(rgb - 0.5, 4).permute(0, 2, 3, 1)
        if use_history and mode == "both":
            # Use original frame coefficients, never the target or decoded history.
            # For each 4x4-pixel group read three matched cells, with four
            # neighboring subcell positions for small misalignments.
            q = F.normalize(self.sub_query(middle), dim=1).permute(0, 2, 3, 1)
            q = (
                q.reshape(f, h, 4, w, 4, 16)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(-1, 16, 16)
            )
            positions = torch.arange(16, device=q.device)
            py, px = positions // 4, positions % 4
            loc = torch.stack(
                [
                    positions,
                    py * 4 + (px - 1).clamp_min(0),
                    py * 4 + (px + 1).clamp_max(3),
                    (py - 1).clamp_min(0) * 4 + px,
                    (py + 1).clamp_max(3) * 4 + px,
                ],
                dim=-1,
            )
            result = []
            for ids, query in zip(indices.reshape(-1, 3).split(256), q.split(256)):
                rgb_patch = (past.reshape(-1, c)[ids] @ BASIS).reshape(-1, 3, 16, 16)
                groups = F.pixel_unshuffle(rgb_patch, 4).reshape(len(ids), 3, 48, 16)
                candidates = groups.permute(0, 3, 1, 2)[:, loc].flatten(2, 3)
                scores = (
                    query[:, :, None] * F.normalize(self.sub_key(candidates), dim=-1)
                ).sum(-1)
                result.append(
                    (F.softmax(scores * 5, dim=-1)[..., None] * candidates).sum(-2)
                )
            sub = (
                torch.cat(result)
                .reshape(f, h, w, 4, 4, 48)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(f, h * 4, w * 4, 48)
            )
        addition = self.sub_out(sub).permute(0, 3, 1, 2)
        return base + (
            native.features[6:](middle + addition) - native.features[6:](middle)
        )


def load_clips(folder, mode):
    clips = []
    for path in sorted(folder.glob("clip-*.pt")):
        clip = torch.load(path, weights_only=True, map_location="cpu")
        for key in ("pred", "truth"):
            z = clip[key].cuda()
            n, h, w, _ = z.shape
            clip[key] = (
                z.reshape(n, h, w, 4, 256).permute(0, 3, 1, 2, 4).contiguous().half()
            )
        clip["target"] = clip["target"].reshape(n, 4, *clip["target"].shape[1:]).cuda()
        clip["routes"] = [None] * n
        if mode != "coarse":
            for j in range(1, n):
                clip["routes"][j] = shortlist(
                    clip["pred"][j], clip["truth"][:j].flatten(0, 1)
                )
        clips.append(clip)
    return clips


def prediction(net, repair, clip, j, mode, live=False):
    z = clip["pred"][j]
    past = clip["truth"][:j].flatten(0, 1)
    ids = shortlist(z, past) if live and j and mode != "coarse" else clip["routes"][j]
    with torch.autocast("cuda", torch.bfloat16):
        pred = net(z, past, ids, repair, mode)
    return pred.float()


def score(net, repair, clip, mode, output):
    target = clip["target"].float() / 255
    values = []
    with torch.no_grad():
        for j in range(len(target)):
            values.append(prediction(net, repair, clip, j, mode).clamp(0, 1))
    img = torch.stack(values)
    n, _, _, h, w = img.shape
    x0, y0, x1, y1 = clip["spec"]["relative_box"]
    ys = slice(round(y0 * h), round(y1 * h))
    xs = slice(round(x0 * w), round(x1 * w))
    hand = img[..., ys, xs]
    ref = target[..., ys, xs]
    err = (img - target).square().mean(2)
    active = target.mean(2).diff(dim=1).abs() >= 5 / 255
    def db(x):
        return float(-10 * torch.log10(x.mean().clamp_min(1e-12)))

    def motion(mask, d):
        return db(d[mask])

    stats = dict(
        first_frame=db(err[0, 0]),
        first_block=db(err[0]),
        later=db(err[1:]),
        later_motion=motion(active[1:], err[1:, 1:]),
        later_hand=db((hand[1:] - ref[1:]).square()),
        later_hand_motion=motion(active[1:, :, ys, xs], err[1:, 1:, ys, xs]),
    )
    # Save measured preview pixels, native to the training input.
    sequence = torch.cat([ref, hand], dim=-1).flatten(0, 1).permute(0, 2, 3, 1)
    with av.open(str(output), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = sequence.shape[2]
        stream.height = sequence.shape[1]
        stream.pix_fmt = "yuv444p"
        for frame in sequence:
            for pkt in stream.encode(
                av.VideoFrame.from_ndarray(
                    (frame * 255).round().byte().cpu().numpy(), format="rgb24"
                )
            ):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["coarse", "fine", "both"])
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1928)
    decoder = torch.load(
        args.cache / "decoder.pt", weights_only=True, map_location="cpu"
    )
    global BASIS
    BASIS = decoder["basis"].cuda().flatten(1)
    repair = OverlapRepair(256)
    repair.grid_detail = GridDetailDecoder()
    repair.load_state_dict(decoder["repair"])
    repair = repair.cuda().eval().requires_grad_(False)
    net = DetailRead().cuda()
    clips = load_clips(args.cache, args.mode)
    assert len(clips) == 3 and all(len(c["pred"]) == 18 for c in clips)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003)
    schedule = torch.Generator().manual_seed(879)
    order = torch.cat(
        [
            torch.randperm(18, generator=schedule)
            for _ in range(math.ceil(args.steps / 18))
        ]
    )
    records = {}
    curve = []
    for step in range(args.steps + 1):
        if step in (0, args.steps):
            with torch.no_grad():
                for i, clip in enumerate(clips):
                    records[f"{step}/clip{i}"] = score(
                        net,
                        repair,
                        clip,
                        args.mode,
                        args.output / f"s{step}-clip{i}.mp4",
                    )
            print(json.dumps({"step": step, "scores": records}), flush=True)
        if step == args.steps:
            break
        j = int(order[step])
        clip = clips[0]
        rgb = prediction(net, repair, clip, j, args.mode)
        target = clip["target"][j].float() / 255
        diff = target.diff(dim=0)
        activity = diff.abs().mean(1, keepdim=True)
        w = 0.5 + 0.5 * (
            activity / activity.mean((-2, -1), keepdim=True).clamp_min(0.002)
        ).clamp_max(24)
        loss = (rgb - target).abs().mean() + 0.25 * (
            (rgb.diff(dim=0) - diff).abs() * w
        ).mean()
        optimizer.param_groups[0]["lr"] = (
            0.0003
            * min(1, (step + 1) / 12)
            * (
                0.1
                + 0.9
                * (1 + math.cos(math.pi * max(0, step - 11) / max(1, args.steps - 12)))
                / 2
            )
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        curve.append(
            dict(
                step=step + 1,
                loss=float(loss.detach()),
                lr=optimizer.param_groups[0]["lr"],
            )
        )
    if args.mode != "coarse":
        for i, clip in enumerate(clips):
            records[f"history_off/clip{i}"] = score(
                net, repair, clip, "coarse", args.output / f"history-off-clip{i}.mp4"
            )
    with torch.no_grad():
        ms = []
        for j in (8, 9, 10, 11, 12, 13):
            torch.cuda.synchronize()
            t = time.perf_counter()
            prediction(net, repair, clips[0], j, args.mode, live=True)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t) * 1000)
    records["read_and_decode_ms"] = sorted(ms[1:])[2]
    records["peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    (args.output / "metrics.json").write_text(json.dumps(records, indent=2))
    (args.output / "curve.json").write_text(json.dumps(curve))
    torch.save(net.state_dict(), args.output / "adapter.pt")


if __name__ == "__main__":
    main()
