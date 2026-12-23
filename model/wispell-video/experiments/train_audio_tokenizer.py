"""Three-song tokenizer probe. No music language model or song labels."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import soundfile as sf
from wispell_video.audio_tokenizer import WispellAudioTokenizer
from wispell_video.continuous_codecs import ContinuousAudioCodec


def snr(x, y):
    return 10 * torch.log10(
        x.square().mean(-1) / (x - y).square().mean(-1).clamp_min(1e-12)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codec", required=True)
    p.add_argument("--refs", required=True)
    p.add_argument("--out", default="trial")
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--warm", type=int, default=320)
    p.add_argument("--flow-steps", type=int, default=1536)
    p.add_argument("--resume-direct", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    torch.manual_seed(41)
    torch.set_num_threads(3)
    root = Path(args.out)
    root.mkdir(exist_ok=True, parents=True)
    codec = ContinuousAudioCodec()
    ck = torch.load(args.codec, weights_only=True, map_location="cpu")
    codec.load_state_dict(ck["model"])
    codec.requires_grad_(False).eval().cuda()
    m = WispellAudioTokenizer().cuda()
    print(
        "params",
        [
            (name, sum(p.numel() for p in mod.parameters()))
            for name, mod in [("codec", codec), *m.named_children()]
        ],
    )
    wav = []
    for i in range(1, 4):
        a, sr = sf.read(Path(args.refs) / f"{i}-ref.wav", dtype="float32")
        assert sr == 24000 and a.shape == (192000,)
        wav.append(a)
    x = torch.tensor(np.stack(wav), device="cuda")
    z = codec.stats.normalize(codec.encode(x)[0]).flatten(0, 1)

    def wave(v):
        return codec.decode(codec.stats.restore(v.reshape(3, -1, 32, 128)))[0].clamp(
            -1, 1
        )

    print("codec", snr(x, wave(z)).tolist(), "std", z.std().item())
    rates = (4, 8, 16, 32)
    n = len(z)
    keep = torch.tensor(rates, device="cuda").repeat_interleave(n)

    def setup(params, lr):
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True
        )

    def update(opt, loss, step, total):
        scale = min(1.0, step / 50) * (
            0.05 + 0.95 * (1 + math.cos(step / total * math.pi)) / 2
        )
        for group in opt.param_groups:
            group["lr"] = scale * group["peak"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    @torch.no_grad()
    def evaluate(phase, step, counts=(0,), write=False):
        m.eval()
        ids = m.encode(z)
        for k in rates:
            prefix = ids[:, :k].contiguous()
            for steps in counts:
                g = torch.Generator(device="cuda").manual_seed(1145)
                noise = torch.randn(z.shape, generator=g, device="cuda")
                pred = m.decode(prefix, steps, noise)
                y = wave(pred)
                print(
                    phase,
                    step,
                    k,
                    steps,
                    "unique",
                    prefix.unique().numel(),
                    "blocks",
                    prefix.unique(dim=0).shape[0],
                    "mse",
                    round(float((pred - z).square().mean()), 7),
                    "snr",
                    *[round(a, 3) for a in snr(x, y).tolist()],
                    "sec",
                    round(time.monotonic() - tic, 2),
                    "GB",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
                if write:
                    np.save(root / f"k{k}-s{steps}.npy", y.cpu().numpy())
        m.train()

    tic = time.monotonic()
    if not (args.resume_direct or args.eval_only):
        opt = setup(
            [
                {"params": m.encoder.parameters(), "peak": 0.00006},
                {"params": m.decoder.parameters(), "peak": 0.0003},
            ],
            0.0003,
        )
        energy = z.square().mean((1, 2)).clamp_min(0.01)
        for i in range(1, args.steps + 1):
            if i == args.warm + 1:
                m.encoder.requires_grad_(False)
                for a in m.encoder.parameters():
                    a.grad = None
                fixed = m.encoder(z)[1]
                print("locked FSQ", i)
            with torch.autocast("cuda", torch.bfloat16):
                q = m.encoder(z)[1] if i <= args.warm else fixed
                ks = keep[torch.randint(len(keep), (n,), device="cuda")]
                pred, _ = m.decoder(q, ks)
                err = pred - z
                loss = (
                    err.square().mean((1, 2)) / energy
                ).mean() + 0.1 * err.abs().mean()
            update(opt, loss, i, args.steps)
            if i == 1 or i % 128 == 0 or i == args.steps:
                evaluate("direct", i, write=i == args.steps)
                torch.save(m.state_dict(), root / "direct.pt")
        del opt
    elif not args.eval_only:
        m.load_state_dict(torch.load(root / "direct.pt", weights_only=True))
    if not args.eval_only:
        m.encoder.requires_grad_(False)
        m.decoder.requires_grad_(False)
        m.zero_grad(set_to_none=True)
        with torch.no_grad():
            q = m.encoder(z)[1].repeat(4, 1, 1)
            base, c = m.decoder(q, keep)
            residual = z.repeat(4, 1, 1) - base
            m.scale.copy_(
                residual.square().mean((0, 1), keepdim=True).sqrt().clamp_min(0.001)
            )
            target = residual / m.scale
        opt = setup([{"params": m.flow.parameters(), "peak": 0.0003}], 0.0003)
        for i in range(1, args.flow_steps + 1):
            j = torch.randint(len(target), (n,), device="cuda")
            goal = target[j]
            eps = torch.randn_like(goal)
            t = torch.rand(n, device="cuda")
            noisy = eps.lerp(goal, t[:, None, None])
            with torch.autocast("cuda", torch.bfloat16):
                v = m.flow(noisy, t, c[j])
                loss = (v - (goal - eps)).square().mean()
            update(opt, loss, i, args.flow_steps)
            if i % 256 == 0 or i == args.flow_steps:
                print("flow loss", i, loss.item())
                evaluate("flow", i, (8,))
                torch.save(m.state_dict(), root / "final.pt")
    else:
        m.load_state_dict(torch.load(root / "final.pt", weights_only=True))
    evaluate("final", 0, (0, 1, 4, 8, 16), True)


if __name__ == "__main__":
    main()
