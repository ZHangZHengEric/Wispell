"""Score every fine-tuning image once per condition under the same seed."""

from pathlib import Path
import os
import json
import torch


def run():
    os.environ.update(SIZE="512", MASK="0")
    script = Path("mask_scaling_trial.py").read_text()
    scope = {}
    exec(script[: script.index("@torch.no_grad()\ndef evaluate")], scope)
    v, head, code, rgb, z, partial, predict, generator = [
        scope[k]
        for k in ("v", "head", "c", "rgb", "z", "partial", "predict", "generator")
    ]
    scores = {}
    for name in [
        "detail64_0",
        "detail64_1",
        "detail512_0",
        "detail512_1",
        "long2048_512_0_0",
        "long2048_512_1_0",
        "long2048_512_1_1",
        "long4096_512_0_0",
        "long8192_512_0_0",
    ]:
        path = Path(name) / "head.pt"
        if not path.is_file():
            continue
        head.load_state_dict(
            torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        )
        n = 64 if name.startswith("detail64_") else 512
        cond, hole = partial(
            code[:512],
            torch.ones(512, device="cuda", dtype=torch.long),
            generator(8877),
        )
        full = scope["isolated"](code[:n])
        rng = generator(808)
        err = []
        for i in range(0, n, 16):
            sl = slice(i, i + 16)
            noise = torch.randn(z[sl].shape, device="cuda", generator=rng) * 0.08
            x = noise.repeat(2, 1, 1, 1)
            c = torch.cat([full[sl], cond[sl]])
            for j in range(2):
                den = predict(c, x, x.new_full((32,), j / 2))
                x = x + (den - x) / (2 - j)
            y = v.decode(x, 128, 128).float().clamp(0, 1).reshape(2, 16, 3, 128, 128)
            err.append((y - rgb[sl]).square().mean(2))
        a, b = torch.cat(err, dim=1)
        pix = hole[:n].repeat_interleave(16, 1).repeat_interleave(16, 2)

        def db(x):
            return float(-10 * x.mean().log10())

        scores[name] = dict(
            n=n,
            full=db(a),
            hole=db(b[pix]),
            visible=db(b[~pix]),
            shared64=db(a[:64]),
            shared64_hole=db(b[:64][pix[:64]]),
        )
        print(name, scores[name], flush=True)
    Path("all-mask.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    with torch.no_grad():
        run()
