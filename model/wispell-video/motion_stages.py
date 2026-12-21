"""Score staged packet decoding on identical hand pixels after a cold-start block."""

import json
import math

import torch


class HandMotionStages:
    labels = ("hold", "motion", "residual", "head", "codec")

    def __init__(self, spec):
        self.spec = spec
        self.errors = {label: 0.0 for label in self.labels}
        self.samples = []
        self.blocks = []
        self.dimensions = set()
        self.pixels = 0

    def add(self, first, target, images, n_flow):
        h, w = target.shape[-2:]
        x0, y0, x1, y1 = self.spec["relative_box"]
        crop = (slice(round(y0 * h), round(y1 * h)), slice(round(x0 * w), round(x1 * w)))

        def cropped(z):
            z = z.float().unflatten(0, (-1, 4))[..., crop[0], crop[1]]
            return z[1:] if first == 0 else z

        truth = cropped(target)
        if not len(truth):
            return
        self.dimensions.add(n_flow)
        self.blocks.extend(range(max(first, 1), first + len(target) // 4))
        active = truth.mean(2).diff(dim=1).abs() >= 5 / 255
        self.pixels += int(active.sum())
        panels = [truth]
        for label in self.labels:
            pred = cropped(images[label]).clamp(0, 1)
            error = (pred - truth).square().mean(2)[:, 1:]
            self.errors[label] += error[active].sum(dtype=torch.float64).item()
            panels.append(pred)
        self.samples.append(torch.stack(panels).mul(255).round().byte().cpu())

    def save(self, directory, index, step):
        if self.blocks != list(range(1, 18)) or self.pixels == 0 or self.dimensions != {384}:
            raise ValueError("clip must cover 17 later blocks with the same motion budget")
        scores = {label: -10 * math.log10(error / self.pixels) for label, error in self.errors.items()}
        record = dict(source=self.spec, checkpoint_step=step, token_dim=2048, motion_dim=384,
                      residual_dim=1664, blocks=self.blocks, moving_pixels=self.pixels,
                      rgb_squared_error=self.errors, psnr=scores)
        (directory / f"clip-{index}.json").write_text(json.dumps(record, indent=2))
        crops = torch.cat(self.samples, dim=1).flatten(1, 2)
        import numpy as np

        np.savez_compressed(directory / f"clip-{index}-frames.npz",
                            **{name: value.permute(0, 2, 3, 1).numpy()
                               for name, value in zip(("original", *self.labels), crops, strict=True)})
