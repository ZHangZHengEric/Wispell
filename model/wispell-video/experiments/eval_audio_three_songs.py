"""Matched sampling for the three-song residual Flow overfit."""

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import soundfile as sf
from train_audio_flow import ContinuousAudioCodec, CausalAudioTokenizer, MultiMel


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--three-step", type=int, default=45500)
    for name in ["refs", "codec", "baseline", "full", "three", "out"]:
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    c = ContinuousAudioCodec().eval()
    c.load_state_dict(
        torch.load(args.codec, map_location="cpu", weights_only=True)["model"]
    )
    c.cuda()
    x = torch.stack(
        [
            torch.from_numpy(sf.read(args.refs / f"{i}-ref.wav", dtype="float32")[0])
            for i in [1, 2, 3]
        ]
    ).cuda()
    assert x.shape == (3, 192000)
    z = c.stats.normalize(c.encode(x)[0])
    m = CausalAudioTokenizer(128, False, True, slots=64, residual=True).eval().cuda()
    mel = MultiMel().cuda()
    noise = torch.stack(
        [
            torch.randn(
                z.shape,
                generator=torch.Generator(device="cuda").manual_seed(i),
                device="cuda",
            )
            for i in range(71, 77)
        ]
    )

    def save(tag, w):
        for i, y in enumerate(w, 1):
            sf.write(
                args.out / f"{i}-{tag}.wav", y.cpu().numpy(), 24000, subtype="FLOAT"
            )

    def decode(y):
        return c.decode(c.stats.restore(y))[0]

    def score(w):
        return torch.stack(
            [
                mel(w, x),
                10
                * torch.log10(
                    x.square().mean(1) / (w - x).square().mean(1).clamp_min(1e-12)
                ),
            ],
            1,
        )

    save("ref", x)
    save("codec", decode(z))
    stats = {"codec": score(decode(z)).tolist()}
    for name, path in [
        ("start", args.baseline),
        ("full", args.full),
        ("three", args.three),
    ]:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["step"] == {"start": 40000, "full": 50000, "three": args.three_step}[name]
        if name == "start":
            fixed = {
                k: v
                for k, v in ck["model"].items()
                if not k.startswith(("flow.", "dec_read.", "base_condition."))
            }
        assert all(torch.equal(ck["model"][k], v) for k, v in fixed.items())
        m.load_state_dict(ck["model"])
        del ck
        ids = m.encode(z)
        base = m.decode(ids, 0, noise[0])
        if name == "start":
            save("direct", decode(base))
            stats["direct"] = score(decode(base)).tolist()
            print("reference", stats, flush=True)
        for n in [1, 4, 8, 16, 32]:
            y = m.decode(ids.repeat(len(noise), 1, 1), n, noise.flatten(0, 1)).view_as(
                noise
            )
            w = torch.stack([decode(v) for v in y])
            save(f"{name}-{n}", w[0])
            scores = torch.stack([score(v) for v in w])
            alignment = F.cosine_similarity(
                (y - base).flatten(2), (z - base).flatten(1), dim=-1
            ).mean(0)
            seed_variance = w.var(0).sum(1) / x.square().sum(1)
            result = dict(
                mean=scores.mean(0).tolist(),
                all_seeds=scores.tolist(),
                cosine=alignment.tolist(),
                variance=seed_variance.tolist(),
            )
            stats[f"{name}-{n}"] = result
            print(
                name,
                n,
                *[
                    round(float(v), 5)
                    for v in (
                        *scores.mean((0, 1)),
                        alignment.mean(),
                        seed_variance.mean(),
                    )
                ],
                flush=True,
            )
    (args.out / "results.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
