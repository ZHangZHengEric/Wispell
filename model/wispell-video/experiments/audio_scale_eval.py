"""Matched free-running 64-ID reconstruction for scale ablations."""

import csv
import soundfile as sf
import torch
from eval_audio_prefix import decode_batch


@torch.no_grad()
def compare(model, codec, mel, refs, root, step):
    waves = []
    for j in range(1, 4):
        wave, sr = sf.read(refs / f"{j}-ref.wav", dtype="float32")
        assert sr == 24000 and wave.shape == (192000,)
        waves.append(torch.from_numpy(wave))
    x = torch.stack(waves).cuda()
    z = codec.stats.normalize(codec.encode(x)[0])
    eps = torch.randn(
        z.shape,
        device=z.device,
        generator=torch.Generator(device=z.device).manual_seed(71),
    )
    ids = model.encode(z)
    window = torch.hann_window(1024, device=x.device)

    def power(w):
        return (
            torch.stft(w, 1024, 256, window=window, return_complex=True).abs().square()
        )

    ref = power(x)
    weak = ref < ref.amax((1, 2), keepdim=True) * 1e-6
    out = root / f"scale-{step}"
    out.mkdir(exist_ok=True)
    rows = []
    metrics = {}
    for n in (0, 1, 2, 4, 8, 16, 32):
        y = decode_batch(model, ids, ids.new_full((3,), 64), eps, steps=n)
        w = codec.decode(codec.stats.restore(y))[0]

        def db(v):
            return 10 * torch.log10(v.clamp_min(1e-15))

        fields = {
            "mel": mel(w, x),
            "snr": db(x.square().sum(1) / (x - w).square().sum(1).clamp_min(1e-12)),
            "weak_db": db((power(w) * weak).sum((1, 2)) / ref.sum((1, 2))),
            "rms_db": db(w.square().mean(1)),
        }
        for name, v in fields.items():
            metrics[f"scale_eval/{name}_{n}"] = v.mean().item()
            metrics[f"song2/{name}_{n}"] = v[1].item()
        for j in range(3):
            rows.append([step, j + 1, n, *[v[j].item() for v in fields.values()]])
            sf.write(
                out / f"{j + 1}-s{n}.wav", w[j].cpu().numpy(), 24000, subtype="FLOAT"
            )
    with (out / "metrics.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "song", "steps", *fields.keys()])
        writer.writerows(rows)
    return metrics
