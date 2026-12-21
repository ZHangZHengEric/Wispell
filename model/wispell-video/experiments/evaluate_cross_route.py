"""Check paired AV-only trials. Use the same two-step evaluator as in training."""

import json
from pathlib import Path
import numpy as np
import torch
from learned_media import LearnedMedia
from continuous_media_eval import video_batches
from train_joint_velocity import rgb
from train_mixed_reconstruction import direct_audio_waveform


def measure(y, gt, snd, wav, mask):
    def later(x):
        return x[4:].unflatten(0, (-1, 4))

    def delta(x):
        return later(x).diff(dim=1)

    m = (delta(gt).abs().mean(2, keepdim=True) > 10 / 255).expand_as(delta(gt))
    a, b = delta(gt)[m], delta(y)[m]
    err = (y - gt).square()
    return np.array(
        [
            float(x)
            for x in (
                err.sum(),
                err.numel(),
                err[4:].sum(),
                err[4:].numel(),
                later(err)[:, 1:][m].sum(),
                a.numel(),
                a @ b,
                a @ a,
                b @ b,
                wav[mask].square().sum(),
                (snd.float() - wav)[mask].square().sum(),
            )
        ]
    )


def scores(v):
    e, n, later_error, k, m, h, ab, aa, bb, p, q = v
    return dict(
        full=10 * np.log10(n / e),
        later=10 * np.log10(k / later_error),
        active=10 * np.log10(h / m),
        cosine=ab / np.sqrt(aa * bb),
        amplitude=np.sqrt(bb / aa),
        relative=np.sqrt((bb + aa - 2 * ab) / aa),
        snr=10 * np.log10(p / q),
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    rows = json.loads(Path("sample.json").read_text())["train"]
    out, frames = {}, {}
    net = LearnedMedia().cuda().eval()
    net.visual.decoder.channels_last_repair = True
    for name in ("r1", "r0.1", "r0"):
        ck = torch.load(
            name + "/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert ck["step"] == 512 and ck["config"]["codec_main_scale"] == 0.02
        net.load_state_dict(ck["model"])
        del ck
        for seed in (1981, 701123):
            for tag in ("", "_codec"):
                if seed != 1981 and tag:
                    continue
                key = name + tag + ("_alt" if seed != 1981 else "")
                parts = []
                for i, row in enumerate(rows):
                    ((clip, wave, mask, rec, pred, snd),) = video_batches(
                        net, row, 192, 4, seed + i, "cuda", sequence_length=16
                    )
                    gt = rgb(clip)
                    if tag:
                        pred = rec
                        snd = direct_audio_waveform(net.sound, wave, mask)
                    pred = pred.float().clamp(0, 1)
                    parts.append(measure(pred, gt, snd, wave, mask))
                    if seed == 1981:
                        for label, x, w in (("source", gt, wave), (key, pred, snd)):
                            frames[f"{label}_{i}"] = (
                                (x.permute(0, 2, 3, 1) * 255)
                                .round()
                                .byte()
                                .cpu()
                                .numpy()
                            )
                            frames[f"{label}_audio_{i}"] = (
                                w.float().flatten().cpu().numpy()
                            )
                out[key] = dict(
                    total=scores(sum(parts)), clips=list(map(scores, parts))
                )
                print(key, out[key]["total"])
    Path("paired.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed("paired.npz", **frames)


if __name__ == "__main__":
    run()
