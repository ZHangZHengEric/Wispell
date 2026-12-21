"""Fixed-seed NFE sweep and independent 16-seed four-way ambiguity checks."""

import argparse
import json
import time
from pathlib import Path

import torch
from train_flow_probe import amp, model, predict, prepare, read
from train_joint_velocity import rgb


def solve(head, cond, arm, noise, n):
    x = noise
    for i in range(n):
        t = x.new_full((len(x),), i / n)
        y = predict(head, cond, arm, x, t)
        if arm in ("D", "E"):
            x = x + y / n
        else:
            x = x + (y - x) / (n - i)
    return x


def db(mse):
    return -10 * torch.log10(mse.clamp_min(1e-12))


def batches(data, n):
    for k in range(0, len(data["h"]), n):
        yield {key: x[k : k + n] for key, x in data.items()}


def generate(vis, data, arm, steps, seed, batch=64):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for d in batches(data, batch):
        z = d["z"]
        cond = prepare(vis.head, d, arm)
        noise = torch.randn(z.shape, device="cuda", generator=gen) * 0.08
        for n in steps:
            out = solve(vis.head, cond, arm, noise, n)
            pred = vis.decode(out, 128, 192).float().clamp(0, 1)
            yield n, pred, d


def sweep(vis, arm, pool, steps):
    for kind, data in pool.items():
        errors = {n: [] for n in steps}
        for n, pred, d in generate(
            vis, data, arm, steps, 901, 64 if kind == "image" else 32
        ):
            errors[n].append(
                (pred - rgb(d["rgb"])).square().reshape(len(d["h"]), -1).mean(-1)
            )
        errors = torch.stack([torch.cat(errors[n]) for n in steps])
        yield dict(
            kind=kind,
            steps=steps,
            psnr=db(errors.mean(1)).tolist(),
            better_than_one=(errors < errors[:1]).float().mean(1).tolist(),
            blocks=errors.size(1),
        )
        torch.save(errors.cpu(), f"{arm}-{kind}-mse.pt")


def ambiguity(vis, arm, data, steps):
    groups, seeds = 32, 16
    targets = rgb(data["rgb"][: 4 * groups]).reshape(groups, 4, -1)
    h = data["h"][: 4 * groups].reshape(groups, 4, 4096)
    for kind, hid in [("clear", h[:, 0]), ("pooled", h.mean(1))]:
        batch = {
            "h": hid.repeat_interleave(seeds, dim=0),
            "z": data["z"][:1].expand(groups * seeds, -1, -1, -1),
        }
        scores = {n: [] for n in steps}
        for n, pred, _ in generate(vis, batch, arm, steps, 12345):
            p = pred.reshape(-1, seeds, targets.size(-1))
            start = sum(len(x) for x in scores[n])
            gt = targets[start : start + len(p)]
            # Each group shares exactly the same condition. Measure spread
            # separately from proximity to a real target.
            mse = (p[:, :, None] - gt[:, None]).square().mean(-1)
            if kind == "clear":
                best = mse[:, :, 0]
            else:
                best = mse.min(-1).values
            counts = (
                torch.nn.functional.one_hot(mse.argmin(-1), 4).any(1).float().mean(1)
            )
            scores[n].append(
                torch.stack((best.mean(1), p.var(1, unbiased=False).mean(1), counts), 1)
            )
        vals = torch.stack([torch.cat(scores[n]).mean(0) for n in steps])
        row = dict(
            kind=kind,
            steps=steps,
            groups=groups,
            seeds=seeds,
            psnr=db(vals[:, 0]).tolist(),
            spread=(255 * vals[:, 1].sqrt()).tolist(),
        )
        if kind == "pooled":
            row["coverage"] = vals[:, 2].tolist()
        yield row


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs",
        nargs="+",
        default=["ref", "D-1024", "C-1024", "A-1024", "B-1024", "E-1024"],
    )
    p.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--val-videos", type=int, default=128)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.38)
    net = model()
    vis = net.visual
    del net
    init = {k: v.cpu() for k, v in vis.head.state_dict().items()}
    pool = {
        "image": read("image", "validation", 512),
        "video": read("video", "validation", a.val_videos),
    }
    for run in a.runs:
        arm = run.split("-")[0]
        if arm == "ref":
            vis.head.load_state_dict(init)
        else:
            path = Path(run + ".pt")
            deadline = time.monotonic() + 600
            while not path.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(path)
                time.sleep(3)
            ck = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            assert ck["arm"] == arm
            vis.head.load_state_dict(ck["head"])
        start = time.monotonic()
        print("evaluating", run, flush=True)
        with open(run + ".jsonl", "w") as f, amp():
            for rows in (
                sweep(vis, arm, pool, a.steps),
                ambiguity(vis, arm, pool["image"], a.steps),
            ):
                for row in rows:
                    row.update(run=run)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    print(
                        run,
                        row["kind"],
                        [round(x, 3) for x in row["psnr"]],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
