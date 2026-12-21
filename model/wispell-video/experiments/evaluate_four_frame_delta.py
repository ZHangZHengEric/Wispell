"""Two-step, paired 0013_white_table diagnostics. Run in the isolated training directory."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from four_frame_delta import DeltaMedia, LearnedMedia
from render_media_av import read_video_window, aligned_audio
from train_joint_velocity import rgb


def metrics(y, gt):
    def hand(z):
        return z[:, :, 34:61, 92:119].unflatten(0, (-1, 4))

    def psnr(mse):
        return float(-10 * mse.mean().log10())

    target, estimate = hand(gt), hand(y)
    d, e = target.diff(dim=1), estimate.diff(dim=1)
    mask = (d.square().mean(2, keepdim=True).sqrt() > 8 / 255).expand_as(d)
    ref, out = d[mask], e[mask]
    err = (y - gt).square()

    def edge(z):
        return torch.cat([z.diff(dim=i).flatten() for i in (-2, -1)])

    true_edge, pred_edge = edge(target), edge(estimate)
    jump = (estimate[1:, 0] - estimate[:-1, -1]) - (target[1:, 0] - target[:-1, -1])
    return dict(
        full=psnr(err),
        hand=psnr(hand(err)),
        active=psnr(hand(err)[:, 1:][mask]),
        amp=float(out.norm() / ref.norm()),
        cos=float(F.cosine_similarity(ref, out, dim=0)),
        edge_error=float((true_edge - pred_edge).norm() / true_edge.norm()),
        boundary_rmse=float(jump.square().mean().sqrt() * 255),
        n_active=int(mask.sum() / 3),
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    path = Path(json.load(open("sample.json"))["train"][0]["file"])
    x = read_video_window(path, 52, 18, 192, include_previous=False).cuda()
    wave, mask = (v.cuda() for v in aligned_audio(path, 52, 18))
    assert not mask.any() and not x[0].any() and tuple(x.shape[2:4]) == (108, 192)
    gt = rgb(x[1:])[4:]
    frames = {}
    results = {}

    def add(key, t):
        frames[key] = (255 * t.permute(0, 2, 3, 1)).round().byte().cpu().numpy()

    add("source", gt)
    results["repeat"] = metrics(
        rgb(x[1:-1, -1:].expand(-1, 4, -1, -1, -1).contiguous()), gt
    )
    for name, klass in (("A", LearnedMedia), ("B", DeltaMedia)):
        ck = torch.load(
            name + "/checkpoint.pt", weights_only=True, map_location="cpu", mmap=True
        )
        assert ck["step"] == 512 and ck["config"]["codec_main_scale"] == 0.02
        data = list(map(json.loads, open(name + "/metrics.jsonl")))
        times = [
            tuple(
                r["train/" + k]
                for k in (
                    "visual_t_zero",
                    "codec_samples",
                    "lr",
                    "codec_lr",
                    "visual_t_positive",
                )
            )
            for r in data[1:]
        ]
        if name == "A":
            times_a = times
        else:
            assert times == times_a and len(times) == 512
        print(
            name,
            [
                (r["step"], round(r["train/video/dit_psnr"], 3))
                for r in data
                if "train/video/dit_psnr" in r
            ],
            flush=True,
        )
        net = klass().cuda().eval()
        net.load_state_dict(ck["model"])
        net.visual.decoder.channels_last_repair = True
        with torch.autocast("cuda", torch.bfloat16):
            for seed in (701123, 821911):
                codec, pred, _ = net(x, wave, mask, seed, sample=True)
                estimate = pred[4:].float()
                results[f"{name}-{seed}"] = metrics(estimate, gt)
                if seed == 701123:
                    add(name, estimate)
                    add(name + "_codec", codec[4:].float())
                    results[name + "_codec"] = metrics(codec[4:].float(), gt)
            handle = net.visual.head.core.register_forward_hook(
                lambda m, inputs, out: torch.zeros_like(out)
            )
            prior = net(x, wave, mask, 701123, sample=True)[1][4:].float()
            handle.remove()
            results[name + "_prior"] = metrics(prior, gt)
        del net, ck
    print(json.dumps(results, indent=2))
    Path("paired.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed("paired.npz", **frames)


if __name__ == "__main__":
    run()
