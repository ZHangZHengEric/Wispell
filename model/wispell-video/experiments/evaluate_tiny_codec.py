"""Replay the two fixed Kinetics train clips from a tiny-v1 working directory."""

import torch
import json
import random
import argparse
import math
from pathlib import Path
import train_standalone_codec as b
from tiny_visual_codec import TinyVisualCodec
from PIL import Image
import av


def save(v, name, dest):
    v = v.movedim(1, -1).mul(255).round().byte().numpy()
    with av.open(str(dest / (name + ".mp4")), "w") as out:
        s = out.add_stream("libx264", rate=24)
        s.width, s.height = v.shape[2], v.shape[1]
        s.pix_fmt = "yuv420p"
        s.options = {"crf": "12", "preset": "fast", "threads": "2"}
        for y in v:
            for p in s.encode(av.VideoFrame.from_ndarray(y, format="rgb24")):
                out.mux(p)
        for p in s.encode():
            out.mux(p)


def ps(v):
    return round(-10 * math.log10(float(v.square().mean())), 3)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int)
    parser.add_argument("--variants", choices=["ABC", "ABD"], default="ABC")
    args = parser.parse_args()
    step = args.step
    torch.set_num_threads(8)

    a = argparse.Namespace(**json.load(open("A/baseline/config.json")))
    rows = b.chunks(a)
    random.Random(a.seed).shuffle(rows)
    dest = Path(
        "compare" + str(step) + ("" if args.variants == "ABC" else args.variants)
    )
    dest.mkdir(exist_ok=True)

    for ix, begin in [(62, 4), (54, 28)]:
        _, path, _, _ = rows[ix]
        x = (
            b.media.read_video_window(Path(path), begin, 24, 512)[1:]
            .movedim(-1, 2)
            .float()
            / 255
        )
        print(ix, path, x.shape)
        gt = x.flatten(0, 1)
        d = gt.diff(dim=0)
        mask = d.abs().mean(1) > 0.05
        inner = torch.arange(len(d)) % 4 != 3
        vs = [gt]
        for rate in args.variants:
            ck = torch.load(
                rate + f"/baseline/step-{step}.pt",
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            assert ck["step"] == step and ck["config"]["tiny"] == rate
            net = TinyVisualCodec(rate).eval().to(memory_format=torch.channels_last)
            net.load_state_dict(ck["model"])

            enc = dec = None
            out = []
            for part in x.split(1):
                z, enc = net.encode(part, enc)
                y, dec = net.decode(z, x.shape[-2:], dec, frames=4)
                out.append(y)
            y = torch.cat(out).flatten(0, 1).clamp(0, 1)
            vs.append(y)
            seam = torch.arange(len(d)) % 4 == 3
            e = y - gt
            p = y.diff(dim=0)
            if ix == 62:
                test = x[-2:-1].clone()
                test[:, :3] = test[:, 3:].clone()
                check = net(test)[0][0, -1].clamp(0, 1)
                print(
                    "cut",
                    rate,
                    ps(e[91]),
                    ps(check - gt[91]),
                    float((check - y[91]).abs().mean()),
                )
                seam[90:] = False
                inner[90:] = False
                mask[90:] = False
            print(
                rate,
                dict(
                    psnr=ps(e),
                    active=ps(e[1:].movedim(1, -1)[mask]),
                    cos=round(
                        float(
                            torch.cosine_similarity(
                                d[inner].flatten(), p[inner].flatten(), dim=0
                            )
                        ),
                        4,
                    ),
                    amp=round(float(p[inner].norm() / d[inner].norm()), 4),
                    inside=float((p - d)[inner].square().mean().sqrt()),
                    seam=float((p - d)[seam].square().mean().sqrt()),
                ),
            )
        v = torch.cat([torch.cat(vs[:2], 3), torch.cat(vs[2:], 3)], 2)
        save(v, str(ix), dest)
        idx = int(d.abs().mean((1, 2, 3)).argmax()) + 1
        Image.fromarray(v[idx].movedim(0, -1).mul(255).round().byte().numpy()).save(
            dest / (str(ix) + ".png")
        )
        print("saved", ix, idx)


if __name__ == "__main__":
    main()
