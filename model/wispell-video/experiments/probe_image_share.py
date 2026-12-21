"""Paired single-rank diagnostic on a copy of a mixed reconstruction checkpoint."""

import json
import sys
import shutil
from pathlib import Path
import torch
import train_mixed_reconstruction as train

root, dest = map(Path, sys.argv[1:3])
share = float(sys.argv[3])
assert share in (0, 0.25)
args = json.loads((root / "args.json").read_text())
dest.mkdir(exist_ok=False)
ck = dest / "checkpoint.pt"
shutil.copyfile(root / "run/checkpoint.pt", ck)
step = torch.load(ck, map_location="cpu", mmap=True, weights_only=True)["step"]
for key, val in [
    ("--out", dest),
    ("--memory-gib", 5.25),
    ("--eval-every", 100000),
    ("--audit-every", 0),
]:
    args[args.index(key) + 1] = str(val)
args.extend(["--resume", "--offline", "--resize-world", "--stop-after", str(step + 16)])
original = train.span_losses
stats = {}


def weighted(*inputs, **kwargs):
    kind = inputs[2][0]
    images, video = inputs[4][:2]
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    out = original(*inputs, **kwargs)
    end.record()
    stats.setdefault(kind, []).append((begin, end))
    if share and images and video and kind in ("image", "video"):
        factor = (share / images if kind == "image" else (1 - share) / video) * (
            images + video
        )
        out = torch.cat((out[:2] * factor, out[2:]))
    return out


@torch.no_grad()
def score(net, packs, a, device):
    net.eval()
    result = {}
    for part, rows in packs.grouped["image"].items():
        mse = torch.zeros(2, device=device)
        count = 0
        for j, row in enumerate(rows[:64]):
            x, refs = train.visual_input(row, a.edge, device)
            gt = train.rgb(x[:, None])
            with torch.autocast("cuda", torch.bfloat16):
                rec, pred = net.reconstruct_image(
                    x,
                    sample=True,
                    references=refs,
                    generator=torch.Generator(device=device).manual_seed(a.seed + j),
                )
            for i, y in enumerate((rec, pred)):
                mse[i] += (y.float().clamp(0, 1) - gt).square().sum()
            count += gt.numel()
        result[part + "_codec"], result[part + "_dit"] = (
            -10 * torch.log10(mse / count)
        ).tolist()
    for kind, events in stats.items():
        result[kind + "_forward_ms"] = sum(x.elapsed_time(y) for x, y in events) / 16
    result["image_share"] = share
    net.train()
    print("probe", result, flush=True)
    return result


train.span_losses = weighted
train.score = score
train.cli(args)
