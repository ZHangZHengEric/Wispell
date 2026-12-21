"""Probe optimizer headroom in the existing shared DiT readout using a damped linear solve."""

import argparse
import json
from pathlib import Path

import swanlab
import torch
from fit_dit_clip import (
    FrozenTrunk,
    DisplayCodec,
    live_inputs,
    one_trunk,
    amp,
    draw,
    advance,
    static_edges,
    evaluate,
)
from audit_hard_pixels import load_head
from head_factorial_models import planes
from wispell_video.picture_loss import block_picture_loss


@torch.no_grad()
def fit(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    a.out.mkdir(exist_ok=True)
    clip = torch.load(a.clip, weights_only=True, map_location="cpu", mmap=True)
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clip, trunk, prefix)
    hs = [one_trunk(trunk, it) for it in items]
    del trunk
    net = load_head(a.head)
    dc = DisplayCodec(a.decoder, "cuda")
    edge = static_edges(clip[0]["frames"][4:])
    with amp():
        conditions = [net.prepare(h, it[2]) for h, it in zip(hs, items)]
    weights = net.raw_condition_readout.readout
    cfg = dict(
        start=str(a.head),
        objective="tail",
        solver="ridge velocity direction with rendered picture line search",
        updates=a.iterations,
        decode_steps=2,
    )
    (a.out / "config.json").write_text(json.dumps(cfg))
    swanlab.init(
        project="wispell-video",
        name=f"{a.out.parent.name}-{a.out.name}",
        config=cfg,
        mode="online",
        on_online_error="raise",
    )

    def rendered_objective():
        # Fixed training noises for line search. Two held-out seeds are used by evaluate().
        errors = []
        for i, (it, c) in enumerate(zip(items, conditions)):
            z = advance(net, c, draw(it, 8319000 + i), 2, 2)
            errors.append((dc.decode(z) - it[4].float() / 255).cpu())
        loss = 0.0
        for i, r in enumerate(errors):
            before = errors[i - 1][-1:].cuda() if i else None
            after = errors[i + 1][:1].cuda() if i + 1 < len(items) else None
            loss += float(
                block_picture_loss(r.cuda(), before, after, len(items), tail=True)
            )
        return loss / len(items)

    def direction(iteration):
        covariance = torch.zeros(4, 2048, 2048, device="cuda")
        rhs = torch.zeros(4, 2048, 256, device="cuda")
        captured = []

        def save_activation(module, args, output):
            captured.append(output)

        hook = net.raw_condition_readout.local_weights.register_forward_hook(
            save_activation
        )
        try:
            for i, (it, c) in enumerate(zip(items, conditions)):
                eps = draw(it, 5400000 + 1000 * iteration + i)
                state = eps
                for node in range(2):
                    with amp():
                        v = net(c, state, eps.new_tensor([node * 0.5]), eps)
                    (activation,) = captured
                    captured.clear()
                    subset = slice((i + node + iteration) % 4, None, 4)
                    features = (
                        activation.float().flatten(2).transpose(1, 2)[:, subset]
                        * hs[i].float()
                    )
                    residual = (
                        planes((it[3].float() - state) / (1 - node * 0.5) - v)
                        .flatten(2)
                        .transpose(1, 2)[:, subset]
                    )
                    # Accumulate in fp32, solve a correlation matrix in double precision.
                    covariance.baddbmm_(features.transpose(1, 2), features)
                    rhs.baddbmm_(features.transpose(1, 2), residual)
                    state = state + 0.5 * v
        finally:
            hook.remove()
        diag = covariance.diagonal(dim1=1, dim2=2).clamp_min(1e-10).sqrt().double()
        matrix = covariance.double() / diag[:, :, None] / diag[:, None, :]
        matrix.diagonal(dim1=1, dim2=2).add_(a.ridge)
        solution = (
            torch.linalg.solve(matrix, rhs.double() / diag[:, :, None])
            / diag[:, :, None]
        )
        return solution.transpose(1, 2).float()

    records = []
    loss = rendered_objective()
    for step in range(1, a.iterations + 1):
        saved = weights.clone()
        delta = direction(step)
        choices = {0.0: loss}
        for alpha in (1.0, 0.5, 0.25, 0.125):
            weights.copy_(saved + alpha * delta)
            choices[alpha] = rendered_objective()
        alpha = min(choices, key=choices.get)
        weights.copy_(saved + alpha * delta)
        loss = choices[alpha]
        scores = evaluate(
            net,
            hs,
            items,
            clip[0],
            dc,
            edge,
            a.out,
            str(step),
            7050,
            step == a.iterations,
        )
        records.append(
            dict(
                step=step,
                alpha=alpha,
                choices=choices,
                full=scores["model_full"],
                hand=scores["model_hand"],
            )
        )
        print(records[-1], flush=True)
        swanlab.log(
            {
                "train/unified": loss,
                "alpha": alpha,
                "recon/full": scores["model_full"],
                "recon/hand": scores["model_hand"],
            },
            step=step,
        )
        (a.out / "trace.json").write_text(json.dumps(records, indent=2))
    evaluate(net, hs, items, clip[0], dc, edge, a.out, str(a.iterations), 107050, True)
    torch.save(
        dict(model=net.state_dict(), step=a.iterations, config=cfg), a.out / "head.tmp"
    )
    (a.out / "head.tmp").replace(a.out / "head.pt")
    swanlab.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "trunk", "decoder", "head", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--ridge", type=float, default=0.01)
    fit(p.parse_args())
