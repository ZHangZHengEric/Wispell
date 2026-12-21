"""Single-device paired evaluation, common video and image noise across all arms."""

import json
import sys
from pathlib import Path
import torch
import numpy as np
import trial as s
from spatial_flow_trial import TrialMedia
from train_mixed_reconstruction import direct_audio_waveform


def motion(y, g):
    def diff(z):
        return z[4:].unflatten(0, (-1, 4)).diff(dim=1)

    a = diff(g)
    mask = (a.abs().mean(2, keepdim=True) > 10 / 255).expand_as(a)
    a, b = a[mask], diff(y)[mask]
    e = (y - g).square()[4:].unflatten(0, (-1, 4))[:, 1:][mask]
    jump = (y - g).unflatten(0, (-1, 4))
    jump = jump[1:, 0] - jump[:-1, -1]
    return [a @ b, a @ a, b @ b, e.sum(), e.numel(), jump.square().sum(), jump.numel()]


def summarize(rows):
    d = np.array([[float(t) for t in x] for x in rows])
    out = {}
    e, n, p, r = d.sum(0)[:4]
    out.update(
        psnr=10 * np.log10(n / e), lpips=p / len(d), seed_rmse=255 * np.sqrt(r / n)
    )
    if d.shape[1] > 4:
        ab, aa, bb, err, count, j, m, power, ae = d.sum(0)[4:]
        out.update(
            cos=ab / np.sqrt(aa * bb),
            amplitude=np.sqrt(bb / aa),
            active=10 * np.log10(count / err),
            jump=255 * np.sqrt(j / m),
            snr=10 * np.log10(power / ae),
        )
    return out


@torch.inference_mode()
def run():
    arm = sys.argv[1]
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.32)
    args = json.load(open("options.json"))
    torch.hub.set_dir(args[args.index("--perceptual-cache") + 1])
    percept = s.LPIPS(net="squeeze", verbose=False).cuda().eval()
    net = TrialMedia(arm).cuda().eval()
    net.visual.decoder.channels_last_repair = True
    ck = torch.load(
        arm + "/checkpoint.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert ck["step"] == 4096 and ck["config"]["arm"] == arm
    net.load_state_dict(ck["model"])
    del ck
    images = json.load(open("images.json"))["train"]
    videos = json.load(open("../av-cross-512/sample.json"))["train"]
    media = {}
    results = {"params": sum(p.numel() for p in net.parameters())}
    for typ, rows in [("image", images), ("video", videos)]:
        data = {}
        for i, row in enumerate(rows):
            if typ == "image":
                x, refs = s.visual_input(row, 192, "cuda")
                gt = s.rgb(x[:, None])

                def draw(seed):
                    with torch.autocast("cuda", torch.bfloat16):
                        c, y = net.reconstruct_image(
                            x,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                        return c, y, None
            else:
                path = Path(row["file"])
                x = s.read_video_window(path, 24, 4, 192, include_previous=False).cuda()
                wave, valid = [t.cuda() for t in s.aligned_audio(path, 24, 4)]
                gt = s.rgb(x[1:])

                def draw(seed):
                    with torch.autocast("cuda", torch.bfloat16):
                        return net(x, wave, valid, seed, sample=True)

            def store(tag, y):
                media[f"{typ}_{i}_{tag}"] = (
                    (y.float().clamp(0, 1).permute(0, 2, 3, 1) * 255)
                    .round()
                    .byte()
                    .cpu()
                    .numpy()
                )

            store("source", gt)
            for k in (1, 2, 4, 8, 16):
                net.visual.head.steps = k
                codec, pred, snd = draw(1981 + i)
                y = pred.float().clamp(0, 1)
                alt = draw(701123 + i)[1].float().clamp(0, 1)
                zero = torch.zeros((), device=y.device)

                def add(tag, y, sound, variance=zero):
                    lp = percept(y, gt, normalize=True).mean()
                    stats = [(y - gt).square().sum(), gt.numel(), lp, variance]
                    if typ == "video":
                        stats += motion(y, gt) + [
                            wave[valid].square().sum(),
                            (sound.float() - wave)[valid].square().sum(),
                        ]
                    data.setdefault(tag, []).append(stats)
                    store(tag, y)

                add(str(k), y, snd, (y - alt).square().sum())
                if k == 2:
                    direct = (
                        direct_audio_waveform(net.sound, wave, valid)
                        if typ == "video"
                        else None
                    )
                    add("codec", codec.float().clamp(0, 1), direct)
                    if typ == "video":
                        for label, w in [
                            ("source", wave),
                            ("codec", direct),
                            ("reconstruction", snd),
                        ]:
                            media[f"audio_{i}_{label}"] = w.float().cpu().numpy()
        results[typ] = {k: summarize(v) for k, v in data.items()}
        results[typ + "_each"] = [summarize([x]) for x in data["2"]]
        print(arm, typ, results[typ]["2"], flush=True)
    Path(arm + "/score.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(arm + "/media.npz", **media)


if __name__ == "__main__":
    run()
