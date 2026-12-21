"""Decode with/without the additive branch, paired by held-out source."""

import json
from pathlib import Path

import torch
from cache_flow_probe import encode
from eval_flow_probe import amp, batches, db, model, prepare, read, rgb, solve


def compare(losses, video):
    # Bootstrap whole clips, never individual correlated frames.
    losses = losses.double().cpu()
    unit = losses.reshape(len(losses), -1, 4 if video else 1).mean(-1)
    n = unit.size(1)
    indices = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(1981))
    dist = db(unit[:, indices].mean(-1))
    return dict(
        psnr=db(unit.mean(1)).tolist(),
        gain_ci95=torch.quantile(
            dist[2] - dist[0], torch.tensor([0.025, 0.975], dtype=torch.double)
        ).tolist(),
        improved=int((unit[2] < unit[0]).sum()),
        sources=n,
    )


@torch.no_grad()
def audit(net, run, kind, data):
    video = kind == "video"
    if run == "full3072":
        # Recompute the conditions, latent and previous frame with the later trunk and codec.
        x = data["rgb"].reshape(-1, 16 if video else 1, 128, 192, 3)
        parts = [encode(net, x0, video) for x0 in x.split(8 if video else 64)]
        data = {key: torch.cat([p[key] for p in parts]).cuda() for key in parts[0]}
    vis = net.visual
    errors = []
    gen = torch.Generator(device="cuda").manual_seed(901)
    with amp():
        for d in batches(data, 32 if video else 64):
            cond = prepare(vis.head, d, "ref")
            eps = torch.randn(d["z"].shape, device="cuda", generator=gen) * 0.08
            gt = rgb(d["rgb"])
            row = []
            for n in (0, 1, 2, 8):
                out = cond[1] if n == 0 else solve(vis.head, cond, "ref", eps, n)
                pixels = vis.decode(out, 128, 192).float().clamp(0, 1)
                row.append((pixels - gt).square().reshape(len(eps), -1).mean(1))
            errors.append(torch.stack(row))
    values = torch.cat(errors, 1)
    if run != "full3072":
        original = torch.load(
            f"{run.split('-')[0]}-{kind}-mse.pt", map_location="cpu", weights_only=True
        )
        torch.testing.assert_close(
            values[1:].cpu(), original[[0, 1, 3]], rtol=0.0001, atol=1e-7
        )
    return dict(run=run, kind=kind, steps=[0, 1, 2, 8], **compare(values, video))


if __name__ == "__main__":
    net = model()
    val = {
        "image": read("image", "validation", 512),
        "video": read("video", "validation", 128),
    }
    with open("ablation.jsonl", "w") as f:
        for run in ["ref", "A-1024", "B-1024", "full3072"]:
            if run == "full3072":
                ck = torch.load(
                    Path("full3072.pt"),
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
                assert ck["step"] == 3072
                net.load_state_dict(ck["model"])
            elif run != "ref":
                net.visual.head.load_state_dict(
                    torch.load(
                        run + ".pt", map_location="cpu", mmap=True, weights_only=True
                    )["head"]
                )
            for kind, data in val.items():
                row = audit(net, run, kind, data)
                print(json.dumps(row), file=f, flush=True)
                print(row, flush=True)
