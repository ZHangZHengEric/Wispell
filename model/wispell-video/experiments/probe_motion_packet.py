"""IKEA motion diagnostic for frozen observed-media checkpoints at 192x108.

Run from an experiment output directory with checkpoint.pt as the argument.
The measured block is visible to the encoder. This tests reconstruction only.
"""
import argparse
from motion_packet import MotionPacket
import json
from pathlib import Path
import numpy as np
import torch
from temporal_media import TemporalAVReconstructor
from render_media_av import read_video_window, aligned_audio
from train_joint_velocity import patch_means, rgb


def media(a):
    return (a.permute(0, 2, 3, 1) * 255).round().to(torch.uint8).cpu().numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--trunk-gain", type=float, default=MotionPacket.trunk_gain)
    args = parser.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = ck["config"]
    assert cfg["one_jump"] and cfg["edge"] == 192
    net = TemporalAVReconstructor(attention_residuals=cfg["attention_residuals"])
    net.load_state_dict(ck["model"])
    net.eval().requires_grad_(False).cuda()
    path = next(
        Path(p)
        for kind, p, _ in cfg["manifests"]
        if kind == "video" and "lack-data" in p
    )
    rows = json.loads(path.read_text())["train"]
    row = next(r for r in rows if Path(r["file"]).name.startswith("0013_white_table"))
    file = path.parent / row["file"]
    assert (
        row.get("start_block", 0) == 0
        and row.get("target_blocks", row["used_frames"] // 4) >= 70
    )
    print(ck["step"])
    vis = net.visual

    def get(file, o, n):
        x = read_video_window(file, o, n, 192, include_previous=True).cuda()
        return x, vis.encode(x[:-1]).float(), vis.encode(x[1:]).float()

    def expand(z):
        return z[..., -256:].repeat(1, 1, 1, 4)

    def frames(z):
        return z.reshape(*z.shape[:3], 4, 256)

    with torch.autocast("cuda", torch.bfloat16):
        pcs = []
        for r in rows[1:12]:
            if r == row or r["used_frames"] < 160:
                continue
            x, prev, z = get(path.parent / r["file"], 20, 16)
            pcs.append(frames(z - expand(prev)).reshape(-1, 256))
        print("calibration", len(pcs))
        with torch.autocast("cuda", enabled=False):
            d = torch.cat(pcs)
            W = torch.linalg.eigh(d.T @ d)[1].contiguous()

        metrics = []
        packet = MotionPacket(W[:, -107:])
        gain = packet.dit_gain

        def sample(f, o, n, save=False):
            x, prev, z = get(f, o, n)
            assert x.shape[2:4] == (108, 192)
            y = x[1:]
            q = x[:-1]
            assert z.shape[1:] == (7, 12, 1024)
            hist = patch_means(q)[:-1]
            import train_joint_velocity as j

            mem = j.base.history_memories(
                vis.head.memory,
                torch.nn.functional.linear(hist, vis.analysis.flatten(1)).flatten(-2),
                prev,
                0,
            )
            gt = rgb(y)
            anchor = expand(prev)
            eps = (
                torch.randn(
                    z.shape,
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(701123),
                )
                * 0.5
            )
            wave, valid = (v.cuda() for v in aligned_audio(f, o, n))
            obs, types = net.observed("video", x, wave, valid)
            hidden = net.trunk(obs, types)
            assert not valid.any()
            item = {}

            def cond(h):
                return vis.head.prepare(h, [prev], memory=mem)

            def solve(h, base=None, gain=1):
                c = cond(h)
                state = eps
                for t in [0.0, 0.5]:
                    v = vis.head(c, state, eps.new_full((n,), t), eps).float()
                    if base is not None:
                        v = packet.mix_velocity(base, eps, v, gain)
                    state = state + 0.5 * v
                return state

            data = {"source": media(gt)}

            def score(name, zz):
                p = vis.decode(zz, 108, 192).float().clamp(0, 1)
                data[name] = media(p)

                def crop(g):
                    return (g[:, :, 34:61, 92:119] if save else g).unflatten(0, (n, 4))

                diff = crop(gt).diff(dim=1)
                region = diff.square().mean(2, keepdim=True).sqrt() > 8 / 255
                d = diff[region.expand_as(diff)]
                e = crop(p).diff(dim=1)[region.expand_as(diff)]
                err = (p - gt).square()
                item[name] = [
                    float(v)
                    for v in (
                        err.mean(),
                        crop(err).mean(),
                        crop(err)[:, 1:][region.expand_as(diff)].mean(),
                        e.norm() / d.norm(),
                        torch.cosine_similarity(d, e, 0),
                    )
                ]

            score("orig", solve(hidden))
            score("prev", anchor)
            score("codec", z)
            token = packet.encode(z - anchor)
            h, base = packet(z, prev, net.trunk, types, args.trunk_gain)
            score("packet", anchor + packet.decode(token))
            score("trunk", base)
            score("orig10", solve(hidden, anchor, 0.1))
            score("new10", solve(h, base, 0.1))
            score("new100", solve(h))
            score("new05", solve(h, base, gain))
            rev = token.reshape(n, 4, 512).flip(1).reshape(n, 2048)
            r = rev + args.trunk_gain * (net.trunk(rev, types) - rev)
            score("reverse", solve(r, anchor + packet.decode(r), gain))
            score("no_change", solve(hidden, anchor, gain))
            score("lag", solve(h.roll(1, 0), anchor + packet.decode(h.roll(1, 0)), gain))
            if save:
                np.savez_compressed(
                    "best.npz",
                    **{
                        k: data[k]
                        for k in ["source", "codec", "orig", "prev", "new05", "trunk"]
                    }
                )
            metrics.append(item)
            print(f.name, o)

        sample(file, 53, 17, True)
        test = [
            r
            for r in rows[12:]
            if r != row
            and r["used_frames"] >= 400
            and r.get("target_blocks", 100) >= 90
        ][:8]
        for r in test:
            sample(path.parent / r["file"], 56, 8)
        Path("best.json").write_text(json.dumps(metrics))
        for group in [metrics[:1], metrics[1:]]:
            print(len(group))
            for name in group[0]:
                z = np.array([g[name] for g in group])
                z[:, :3] = -10 * np.log10(z[:, :3])
                print(name, z.mean(0).round(4))


if __name__ == "__main__":
    main()
