"""Replay image scaling checkpoints through the mixed model's actual sampling path."""

from pathlib import Path
import os
import random
import json
import numpy as np
from PIL import Image, ImageOps
import torch
from conditional_media import ConditionalMedia
from train_joint_velocity import rgb


@torch.no_grad()
def main(root, step):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.32)
    torch.set_float32_matmul_precision("high")
    model = ConditionalMedia().cuda().eval()
    ck = torch.load(
        root / "E256/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(ck["model"])
    folder = root / ("detail512_0" if step == 1024 else f"long{step}_512_0_0")
    model.visual.head.load_state_dict(
        torch.load(folder / "head.pt", map_location="cpu", weights_only=True, mmap=True)
    )
    args = json.load(open(root.resolve().parent / "learned-av-cross10-sttd20/args.json"))
    manifest = Path(args[args.index("--image") + 1])
    rows = json.load(open(manifest))["train"]
    random.Random(1981).shuffle(rows)
    images = []
    for r in rows[:512]:
        with Image.open(manifest.parent / r["file"]) as im:
            images.append(
                np.asarray(
                    ImageOps.fit(
                        im.convert("RGB"), (128, 128), Image.Resampling.LANCZOS
                    )
                )
            )
    x = torch.tensor(np.stack(images), device="cuda")
    ref = rgb(x[:, None])
    z = torch.cat([model.visual.encode_target_grid(p) for p in x.split(16)])
    code = model.reader.image_in(z)
    cond = torch.cat(
        [model.trunk(row[None], row.new_zeros(1, dtype=torch.long)) for row in code]
    )

    def sample(steps, seed):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        model.visual.head.steps = steps
        with torch.autocast("cuda", torch.bfloat16):
            return (
                torch.cat(
                    [
                        model.visual.sample_image(h, 128, 128, generator=rng)
                        for h in cond.split(16)
                    ]
                )
                .float()
                .clamp(0, 1)
            )

    codec = (
        torch.cat([model.visual.decode(p, 128, 128) for p in z.split(16)])
        .float()
        .clamp(0, 1)
    )
    outputs = dict(
        source=ref,
        codec=codec,
        two=sample(2, 808),
        eight=sample(8, 808),
        other=sample(2, 809),
    )
    stats = {}
    for key, y in outputs.items():
        if key == "source":
            continue
        mse = (y - ref).square().mean((1, 2, 3))
        stats[key] = float(-10 * mse.mean().log10())
        if key == "two":
            stats["quantiles"] = (
                (-10 * mse.log10()).quantile(mse.new_tensor([0.1, 0.5, 0.9])).tolist()
            )
    stats["seed_change"] = float(
        255 * (outputs["two"] - outputs["other"]).square().mean().sqrt()
    )
    print(step, stats, flush=True)
    (folder / "replay.json").write_text(json.dumps(stats))
    np.savez_compressed(
        folder / "replay.npz",
        **{
            k: (v[:12].movedim(1, -1) * 255).round().byte().cpu().numpy()
            for k, v in outputs.items()
        },
    )


if __name__ == "__main__":
    for value in os.environ["BUDGETS"].split(","):
        main(Path(os.getenv("FLOW_ROOT", "..")), int(value))
