"""Train-only controlled ambiguity. No target images or IDs fed to the sampler."""

import json
import os
import itertools
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import trial as s
from spatial_flow_trial import TrialMedia

torch.manual_seed(1981)
torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.cuda.set_per_process_memory_fraction(0.38)
torch.set_float32_matmul_precision("high")


@torch.no_grad()
def setup():
    rows = json.load(open("../av-cross-512/sample.json"))["train"][:4]
    net = TrialMedia("B").cuda().eval()
    ck = torch.load("B/checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)
    assert ck["step"] == 4096
    net.load_state_dict(ck["model"])
    v = net.visual
    frames = []
    for row in rows:
        x = s.read_video_window(Path(row["file"]), 24, 4, 192, include_previous=False)[
            1:
        ]
        x = x.flatten(0, 1)[[0, 8, 4, 12, 2, 10, 6, 14]]
        frames.append(
            F.interpolate(
                x.permute(0, 3, 1, 2).float(),
                (112, 192),
                mode="bilinear",
                align_corners=False,
            )
            .round()
            .byte()
        )
    x = torch.cat(frames).cuda().permute(0, 2, 3, 1).contiguous()
    z = v.encode_target_grid(x).float()
    c = torch.cat(
        [net.trunk(*net.observed("image", i[None], None, None)) for i in x]
    ).float()
    assert c.shape == (32, 2048)
    codes = torch.stack(
        [c.reshape(-1, n, 2048).mean(1).repeat_interleave(n, 0) for n in [1, 2, 4]]
    )
    return v, codes, z, s.rgb(x[:, None])


v, codes, z, gt = setup()
head = v.head
v.requires_grad_(False)
head.requires_grad_(True)
aligned = os.getenv("ALIGNED", "0") == "1"
matched = os.getenv("MATCHED", "0") == "1"
control = matched and os.getenv("RANDOM_PAIR", "0") == "1"
prefix = "unpaired" if control else ("matched" if matched else "uncertain")
pair_rng = torch.Generator(device="cuda").manual_seed(286)
if matched:
    head.branch = torch.nn.Embedding(
        4,
        head.core.mod[1].in_features
        if isinstance(head.core.mod, torch.nn.Sequential)
        else head.core.mod.in_features,
    ).cuda()
    torch.nn.init.normal_(head.branch.weight, std=0.18)
    perms = torch.tensor(list(itertools.permutations(range(4))), device="cuda")
opt = torch.optim.AdamW(head.parameters(), lr=8e-5, fused=True)
assert not (aligned and matched)
if aligned:
    prefix = "original"
sigma = 0.5 if aligned else 0.08


def predict(c, state, t, mode=None, noise=None):
    if aligned:
        with torch.autocast("cuda", torch.bfloat16):
            prepared = head.prepare_image(c, *z.shape[1:3])
            velocity = head(prepared, state, t, noise)
        return state + (1 - t[:, None, None, None]) * velocity.float()
    with torch.autocast("cuda", torch.bfloat16):
        cond, base = head.prepare_image(c, *z.shape[1:3])
        if matched:
            cond = (cond[0] + head.branch(mode), *cond[1:])
        raw = head.core(cond, state, t, torch.zeros_like(state)).float()
    return base.float() + 0.05 * raw


@torch.no_grad()
def evaluate(step):
    g = torch.Generator(device="cuda").manual_seed(123)
    seeds = torch.randn((16, *z.shape), generator=g, device="cuda") * sigma

    def decode(x):
        return torch.cat(
            [v.decode(p, 112, 192).float().clamp(0, 1) for p in x.split(16)]
        )

    ref = decode(z)
    out = {"gt": gt, "codec": ref}
    stats = {}
    for level, n in enumerate((1, 2, 4)):
        ids = torch.arange(0, len(z), n, device="cuda")
        target = ref.reshape(len(ids), n, *ref.shape[1:])
        real = gt.reshape_as(target)
        for steps in [2, 8]:
            x = seeds[:, ids].flatten(0, 1)
            c = codes[level, ids].repeat(16, 1)
            # Same branch throughout the ODE. Its random bits are removed from the grid.
            mode = x.flatten(1)[:, :4].argmax(-1)
            if matched:
                x.flatten(1)[:, :4].zero_()
            noise = x.clone()
            for j in range(steps):
                den = torch.cat(
                    [
                        predict(a, b, b.new_full((len(b),), j / steps), m, eps)
                        for a, b, m, eps in zip(
                            c.split(32), x.split(32), mode.split(32), noise.split(32)
                        )
                    ]
                )
                x = x + (den - x) / (steps - j)
            y = decode(x).reshape(16, len(ids), *ref.shape[1:]).transpose(0, 1)
            err = (y[:, :, None] - target[:, None]).square().mean((-1, -2, -3))
            best = err.argmin(2)
            match = real[torch.arange(len(ids), device="cuda")[:, None], best]

            def rms(x):
                return float(x.square().mean().sqrt() * 255)

            def psnr(x):
                return float(-10 * x.square().mean().log10())

            stats[f"{n}_{steps}"] = dict(
                nearest_rgb=psnr(y - match),
                paired_rgb=psnr(y - real[:, :1]),
                nearest_codec=float(-10 * err.amin(2).mean().log10()),
                spread=rms(y - y.mean(1, keepdim=True)),
                true_spread=rms(target - target.mean(1, keepdim=True)),
                coverage=float(F.one_hot(best, n).amax(1).float().mean()),
                mean_codec=psnr(y - target.mean(1, keepdim=True)),
            )
            out[f"{n}_{steps}"] = y[:, :4]
    print(step, stats, flush=True)
    Path(f"{prefix}{step}.json").write_text(json.dumps(stats, indent=2))
    np.savez_compressed(
        f"{prefix}{step}.npz",
        **{
            k: (a.movedim(-3, -1) * 255).round().byte().cpu().numpy()
            for k, a in out.items()
        },
    )


print(z.shape, z.std(), gt.shape, flush=True)
for step in range(1, 2049):
    ids = torch.randint(len(z), (24,), device="cuda")
    level = torch.randint(3, (24,), device="cuda")
    t = ((torch.rand(24, device="cuda") - 0.25) / 0.75).clamp_min(0)
    opt.zero_grad(set_to_none=True)
    if aligned:
        c = codes[level, ids]
        noise = torch.randn_like(z[ids]) * sigma
        with torch.no_grad():
            initial = predict(c, noise, torch.zeros_like(t), noise=noise)
            state = torch.lerp(noise, initial, t[:, None, None, None])
        den = predict(c, state, t, noise=noise)
        loss = (den - z[ids]).square().mean() * 1000
    elif matched:
        # Six conditions x four branches. All branches see identical condition values.
        n = 1 << level[:6]
        first = (ids[:6] // n) * n
        target = z[first[:, None] + torch.arange(4, device="cuda")[None] % n[:, None]]
        c = codes[level[:6], first].repeat_interleave(4, 0)
        modes = torch.arange(4, device="cuda").repeat(6)
        state = torch.randn_like(z[ids]) * sigma
        state.flatten(1)[:, :4].zero_()
        t = t[:6].repeat_interleave(4)
        with torch.no_grad():
            initial = predict(c, state, torch.zeros_like(t), modes)
            state = torch.lerp(state, initial, t[:, None, None, None])
        den = predict(c, state, t, modes).unflatten(0, (6, 4))
        costs = (den[:, :, None] - target[:, None]).square().flatten(3).mean(-1)
        assignment = costs[:, torch.arange(4, device="cuda"), perms].mean(-1)
        if control:
            chosen = torch.randint(24, (6, 1), device="cuda", generator=pair_rng)
            loss = assignment.gather(1, chosen).mean() * 1000
        else:
            loss = assignment.min(-1).values.mean() * 1000
    else:
        state = torch.lerp(
            torch.randn_like(z[ids]) * sigma, z[ids], t[:, None, None, None]
        )
        den = predict(codes[level, ids], state, t)
        loss = (den - z[ids]).square().mean() * 1000
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.param_groups[0]["lr"] = 8e-5 * min(1.0, step / 64, (2112 - step) / 512)
    opt.step()
    if step % 100 == 1:
        print(step, float(loss.detach()), flush=True)
    if step in (512, 2048):
        evaluate(step)

# Same training frames, new pairings. No weight updates.
if matched and not control:
    order = torch.arange(32, device="cuda").reshape(-1, 4)[:, [0, 2, 1, 3]].flatten()
    z, gt = z[order], gt[order]
    codes = codes[:, order].contiguous()
    codes[1] = codes[0].reshape(-1, 2, 2048).mean(1).repeat_interleave(2, 0)
    prefix = "reshuffled"
    evaluate(step)
