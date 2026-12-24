"""Fixed-noise prefix sweep for Wispell Audio. Only scalar results go online."""
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from eval_audio_prefix import decode_batch


@torch.no_grad()
def sweep(model, codec, mel, refs, root, step):
    waves = []
    for i in range(1, 4):
        x, rate = sf.read(Path(refs) / f"{i}-ref.wav", dtype="float32")
        assert x.ndim == 1 and rate == 24000 and len(x) == 192000
        waves.append(x)
    x = torch.tensor(np.stack(waves), device="cuda")
    z = codec.stats.normalize(codec.encode(x)[0])
    noise = torch.randn(z.shape, device=z.device, generator=torch.Generator(device=z.device).manual_seed(71))
    ids = model.encode(z)
    cases = [(str(k), k, ids) for k in range(1, model.slots + 1)]
    perm = np.random.default_rng(421).permutation(ids.shape[1])
    order = np.empty_like(perm)
    order[perm] = np.roll(perm, 1)
    for k in (4, 8, 16, 24, 28, 32, 48, 60):
        if k >= model.slots:
            continue
        changed = ids.clone()
        changed[:, :, k:] = ids[:, order, k:]
        cases.append((f"shuffle_after_{k}", model.slots, changed))
    out = root / f"sweep-{step}"
    out.mkdir(exist_ok=True)
    metrics = {}
    for start in range(0, len(cases), 8):
        part = cases[start:start+8]
        counts = ids.new_tensor([k for _, k, _ in part]).repeat_interleave(len(x))
        y = decode_batch(model, torch.cat([v for _, _, v in part]), counts, noise.repeat(len(part),1,1,1))
        for (name, _, _), v in zip(part, y.chunk(len(part))):
            w = codec.decode(codec.stats.restore(v))[0]
            metrics[f"sweep_mel/{name}"] = mel(w,x).mean().item()
            metrics[f"sweep_snr/{name}"] = (10 * torch.log10(
                x.square().sum(1)/(w-x).square().sum(1).clamp_min(1e-10))).mean().item()
            if name in ("1","2","4","8","16","32","64","shuffle_after_32","shuffle_after_4","shuffle_after_16"):
                for i, wave in enumerate(w.cpu().numpy(),1):
                    sf.write(out / f"{i}-{name}.wav", wave, 24000, subtype="FLOAT")
    if model.residual:
        for k in (1, 2, 4, 8, 16, 32, 64):
            y = decode_batch(model, ids, ids.new_full((len(ids),), k), noise, steps=0)
            w = codec.decode(codec.stats.restore(y))[0]
            metrics[f"direct_mel/{k}"] = mel(w,x).mean().item()
            metrics[f"direct_snr/{k}"] = (10 * torch.log10(
                x.square().sum(1)/(w-x).square().sum(1).clamp_min(1e-10))).mean().item()
            for i, wave in enumerate(w.cpu().numpy(),1):
                sf.write(out / f"{i}-direct-{k}.wav", wave, 24000, subtype="FLOAT")
    return metrics
