"""Cache real, disjoint visual conditions from a frozen Wispell Omni B checkpoint."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from compare_dit_gain import AutoConfig, GainField, micro, register_moe, tr


class FrozenMedia(micro.MicroMedia):
    field_type = GainField


def model():
    torch.backends.mha.set_fastpath_enabled(False)
    register_moe()
    ck = torch.load("baseline.pt", weights_only=True, map_location="cpu", mmap=True)
    net = FrozenMedia(AutoConfig.from_pretrained(".", local_files_only=True))
    net.load_state_dict(ck["model"])
    net.visual.head.gain = 0.2
    print("Frozen B", ck["step"], flush=True)
    return net.requires_grad_(False).eval().cuda()


def load(record):
    path, video = record
    if video:
        x = tr.read_video_window(path, 0, 4, 320)[1:].flatten(0, 1)
    else:
        x = tr.example("image", path, None, 384, 1, "cpu")
    # Keep the same landscape crop for every frame in a clip.
    h, w = x.shape[1:3]
    scale = max(128 / h, 192 / w)
    ih, iw = round(scale * h), round(scale * w)
    y, z = (ih - 128) // 2, (iw - 192) // 2
    x = F.interpolate(
        x.permute(0, 3, 1, 2).float(),
        (ih, iw),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return x[:, :, y : y + 128, z : z + 192].round().byte().permute(0, 2, 3, 1)


def live_features(net, x, video):
    """Keep the full computation graph for the joint visual reconstruction run."""
    b = len(x)
    with torch.autocast("cuda", torch.bfloat16):
        z = net.visual.encode(x.flatten(0, 1).unflatten(0, (-1, 4)) if video else x)
        if video:
            clips = z.unflatten(0, (b, 4))
            zero = net.visual.encode(torch.zeros_like(x[:1, :4]))
            prev = torch.cat(
                (zero.expand(b, -1, -1, -1)[:, None], clips[:, :-1]), 1
            ).flatten(0, 1)
            obs = net.reader(net.compress(z - prev[..., -256:].repeat(1, 1, 1, 4)))
        else:
            obs = net.reader.image_in(z.float())
        obs = obs.reshape(b, -1, 4096)
        result = dict(
            z=z, obs=obs, h=temporal_hidden(net.trunk, obs, video).flatten(0, 1)
        )
        if video:
            result["prev"] = prev
        return result


def temporal_hidden(t, obs, video):
    """MicroTrunk with an independent causal history for each source."""
    with torch.autocast("cuda", torch.bfloat16):
        tags = torch.full(obs.shape[:2], int(video), device="cuda", dtype=torch.long)
        size = obs.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        inp = (obs / size + t.modality(tags)) * t.input_rms
        out = t.body(inputs_embeds=inp, use_cache=False).last_hidden_state
        h = F.rms_norm(out.float(), (4096,)) * size
        hidden = obs + t.gate(obs).sigmoid() * (h - obs)
        return hidden


@torch.no_grad()
def encode(net, x, video):
    # Run independent visual-only sequences. No audio or cross-file context.
    b = len(x)
    x = x.cuda()
    live = live_features(net, x, video)
    z, obs = live["z"], live["obs"]
    hidden = live["h"].reshape(b, -1, 4096)
    if video:
        prev = live["prev"]
    with torch.autocast("cuda", torch.bfloat16):
        t = net.trunk
        tags = torch.full(obs.shape[:2], int(video), device=x.device, dtype=torch.long)
        if not hasattr(encode, "checked"):
            ref = t(obs[0], tags[0])
            print("trunk max diff", (ref - hidden[0]).abs().max().item())
            torch.testing.assert_close(hidden[0], ref, rtol=0.03, atol=0.003)
            encode.checked = True
    data = dict(
        z=z.cpu(),
        h=hidden.flatten(0, 1).cpu(),
        rgb=x.unflatten(1, (4, 4)).flatten(0, 1).cpu() if video else x.cpu(),
    )
    if video:
        data["prev"] = prev.cpu()
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos", type=int, default=1024)
    p.add_argument("--val-videos", type=int, default=128)
    args = p.parse_args()
    paths = json.loads(Path("train_args.json").read_text())
    torch.manual_seed(1981)
    net = model()
    with ThreadPoolExecutor(5) as pool:
        for video in (False, True):
            path = Path(paths[7 if video else 3])
            rows = json.loads(path.read_text())
            assert not {r["id"] for r in rows["train"]} & {
                r["id"] for r in rows["validation"]
            }
            for split in ("validation", "train"):
                dest = Path(("video" if video else "image") + "-" + split)
                dest.mkdir(exist_ok=True)
                batch = 8 if video else 64
                count = (
                    (args.videos if split == "train" else args.val_videos)
                    if video
                    else len(rows[split])
                )
                records = rows[split][:]
                random.Random(1981).shuffle(records)
                for k in range(0, min(len(records), count), batch):
                    out = dest / f"{k:05d}.pt"
                    if out.exists():
                        continue
                    chunk = records[k : min(k + batch, count)]
                    data = encode(
                        net,
                        torch.stack(
                            list(
                                pool.map(
                                    load,
                                    [(path.parent / r["file"], video) for r in chunk],
                                )
                            )
                        ),
                        video,
                    )
                    data["ids"] = [r["id"] for r in chunk]
                    torch.save(data, out.with_suffix(".part"))
                    out.with_suffix(".part").replace(out)
                    if k % (batch * 8) == 0:
                        print(
                            dest,
                            k,
                            len(data["z"]),
                            float(data["z"].float().std()),
                            flush=True,
                        )
                print("done", dest, count, flush=True)


if __name__ == "__main__":
    main()
