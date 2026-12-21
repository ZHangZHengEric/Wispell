"""Where does the visual head reduce error in the trained Codec grid?

Use the linear synthesis columns at each cell, with the actual selected
support after transmission. These are orthogonal components of the error,
not independent causal effects or a bound on nonlinear reconstruction.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch

from audit_all_sources import SkipTransformer
from audit_reconstruction_target import load_checkpoint, prefetch, schedule, tr
from rank_condition import receive
from sparse_heads import decode_pairs


class GridSubspaces:
    def __init__(self, writer):
        if writer.ndim != 2 or writer.shape[0] < writer.shape[1]:
            raise ValueError("expected independent synthesis columns")
        self.writer = writer
        self.gram = writer.T @ writer
        torch.linalg.cholesky(self.gram)
        self.basis = torch.linalg.qr(writer, mode="reduced").Q

    def energy(self, errors, mask):
        """errors: [cells, paths, grid channels], mask: [cells, writer columns]."""
        n, paths, d = errors.shape
        if mask.shape != (n, self.writer.size(1)) or d != self.writer.size(0):
            raise ValueError("grid shape mismatch")
        total = errors.square().sum(-1)
        full = (
            total if self.basis.size(1) == d else (errors @ self.basis).square().sum(-1)
        )
        # Project onto active columns using A(A^T A)^-1 A^T, never assuming
        # that columns are orthogonal after training. Pad with independent
        # unit entries for cells with fewer nonzero transmitted coefficients.
        k = max(1, int(mask.sum(-1).max()))
        valid, ix = mask.float().topk(k, sorted=False)
        rhs = (errors @ self.writer).gather(-1, ix[:, None].expand(-1, paths, -1))
        rhs = rhs.transpose(1, 2) * valid[:, :, None]
        gram = self.gram[ix[:, :, None], ix[:, None, :]]
        gram = gram * valid[:, :, None] * valid[:, None, :] + torch.diag_embed(
            1 - valid
        )
        kept = (rhs * torch.linalg.solve(gram, rhs)).sum(1)
        parts = torch.stack((kept, full - kept, total - full), -1)
        if not torch.isfinite(parts).all() or (parts < -2e-4 * total[..., None]).any():
            raise ValueError("unstable partition of grid error")
        return parts.clamp_min(0)


def projections(head):
    def cast(layer):
        return layer.weight.detach().bfloat16().float()

    image = GridSubspaces(cast(head.image_out).T)
    video = GridSubspaces(cast(head.expand) @ cast(head.writer.proj))
    return image, video


def observe(net, item, seed, tensors):
    kind, info, start, n, *_ = item
    x, refs, wave, valid = tensors
    video = kind == "video"
    label = ("av" if valid.any() else "silent") if video else "image"
    head = net.visual.head
    with torch.autocast("cuda", torch.bfloat16):
        raw = net.observed(kind, x, wave, valid)[0]
        head.ablation, head.calls, head.steps = "two", 0, 2
        if video:
            # Install after observation: motion search may run the writer
            # on several candidates. Only the selected packet counts.
            inputs = []
            handle = head.writer.proj.register_forward_pre_hook(
                lambda _, args: inputs.append(args[0])
            )
            try:
                _, y, _ = net(x, wave, valid, seed, sample=True, block_condition=raw)
            finally:
                handle.remove()
            (coefficients,) = inputs
            target = net.visual.encode(x[1:])
        else:
            _, y = net.reconstruct_image(
                x,
                sample=True,
                references=refs,
                block_condition=raw,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
            target = net.visual.encode_target_grid(x)
            unpack = receive if getattr(head, "rank_image", False) else decode_pairs
            coefficients = unpack(raw, *target.shape[1:3])
        assert head.calls == 2 and len(raw) == n
        ctx, noise, final = head.condition, head.start, head.final_grid
        del head.condition, head.start, head.final_grid
        head.ablation = None
        blocks = head.core.blocks
        head.core.blocks = torch.nn.ModuleList(SkipTransformer() for _ in blocks)
        try:
            local = head.sample_endpoint_flow(ctx, noise)
        finally:
            head.core.blocks = blocks
    gt = tr.rgb(x[1:] if video else x[:, None])
    data = dict(
        label=label,
        source=info["id"],
        start=start,
        seed=seed,
        pixels=gt.numel(),
        sse=float((y.float().clamp(0, 1) - gt).square().sum()),
    )
    error = torch.stack([target.float() - p for p in (ctx[1], local, final)], -2)
    return data, error.flatten(0, 2), coefficients.flatten(0, 2) != 0


@torch.inference_mode()
def measure(net, args, meta):
    head = net.visual.head
    if not net.trunk.bypass or not getattr(head, "pair_image", False):
        raise ValueError("expected a pair or rank head without a time trunk")
    image, video = projections(head)
    draw = (s for s in schedule(args, False) if s[0][0] != "music")
    totals = defaultdict(Counter)
    path = Path(f"subspaces-{meta['arm']}-{meta['step']}.jsonl")
    with ThreadPoolExecutor(max_workers=3) as pool, path.open("x") as out:
        for i, (item, seed, xs) in enumerate(prefetch(pool, draw)):
            row, errors, mask = observe(
                net, item, seed, tr.stage_inputs([xs], "cuda")[0]
            )
            space = image if row["label"] == "image" else video
            split = space.energy(errors, mask).double().sum(0)
            torch.testing.assert_close(
                split.sum(1), errors.double().square().sum((0, 2)), rtol=2e-5, atol=1e-8
            )
            metrics = {}
            for method, vector in zip(("projection", "local", "full"), split.tolist()):
                for k, value in zip(("selected", "other", "outside"), vector):
                    metrics[method + "/" + k] = value
            t = totals[row["label"]]
            t.update(metrics)
            t.update(sources=1, pixels=row["pixels"], sse=row["sse"])
            print(json.dumps(dict(**row, errors=metrics), allow_nan=False), file=out)
            if i % 128 == 127:
                print("sources", i + 1, flush=True)
                out.flush()
    for t in totals.values():
        t["psnr"] = 10 * math.log10(t.pop("pixels") / t.pop("sse"))
    return totals


if __name__ == "__main__":
    model, argv, metadata = load_checkpoint()
    print(json.dumps(measure(model, argv, metadata), allow_nan=False))
