"""Full-clip L-BFGS on the actual differentiable two-step RGB reconstruction."""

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
    static_edges,
    evaluate,
)
from audit_hard_pixels import load_head
from wispell_video.picture_loss import block_picture_loss


def fit(a):
    torch.set_num_threads(1)
    data = torch.load(a.clip, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(data, trunk, prefix)
    with torch.no_grad():
        hs = [one_trunk(trunk, it) for it in items]
    del trunk
    net = load_head(a.head)
    net.seed_velocity.requires_grad_(False)
    model_params = [v for v in net.parameters() if v.requires_grad]
    dc = DisplayCodec(a.decoder, "cuda")
    dc.codec.requires_grad_(False)
    dc.refine.requires_grad_(False)
    edge = static_edges(data[0]["frames"][4:])
    seeds = [83170000 + i for i in range(len(items))]
    a.out.mkdir(exist_ok=True)
    cfg = dict(
        start=str(a.head),
        updates=a.steps,
        objective="tail",
        optimizer="full-clip LBFGS",
        history=a.history,
        clip_blocks=len(items),
        noise=seeds[0],
        train_scale=100.0,
        decode_steps=2,
        flow_weight=0.0,
    )
    (a.out / "config.json").write_text(json.dumps(cfg))
    swanlab.init(
        project="wispell-video",
        name=f"{a.out.parent.name}-{a.out.name}",
        config=cfg,
        mode="online",
        on_online_error="raise",
    )
    optimizer = torch.optim.LBFGS(
        model_params,
        lr=0.7,
        max_iter=1,
        history_size=a.history,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-12,
        tolerance_grad=1e-11,
    )

    def reconstruct(i):
        it = items[i]
        eps = draw(it, seeds[i])
        with amp():
            cond = net.prepare(hs[i], it[2])
            half = eps + 0.5 * net(cond, eps, eps.new_zeros(1), eps)
            z = half + 0.5 * net(cond, half, eps.new_full((1,), 0.5), eps)
            return dc.decode(z)

    last_value = None
    calls = 0

    def closure():
        nonlocal last_value, calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            residuals = [
                (reconstruct(i) - it[4].float() / 255).cpu()
                for i, it in enumerate(items)
            ]
        value = torch.zeros((), device="cuda")
        count = len(items)
        for i, it in enumerate(items):
            e = residuals[i].cuda().requires_grad_()
            before = residuals[i - 1][-1:].cuda() if i else None
            after = residuals[i + 1][:1].cuda() if i + 1 < count else None
            local = 100 / count * block_picture_loss(e, before, after, count, tail=True)
            (grad,) = torch.autograd.grad(local, e)
            rgb = reconstruct(i)
            if calls == 1 and i in (0, 16, 71):
                torch.testing.assert_close(
                    rgb.detach() - it[4].float() / 255, e.detach(), rtol=0, atol=0
                )
            rgb.backward(grad)
            value += local.detach()
        last_value = value.item()
        if not torch.isfinite(value):
            raise ValueError("nonfinite picture objective")
        return value

    for step in range(1, a.steps + 1):
        initial = float(optimizer.step(closure))
        if step == 1 or step % 4 == 0:
            print(
                "iteration",
                step,
                "before",
                initial,
                "latest",
                last_value,
                "closures",
                calls,
                flush=True,
            )
            swanlab.log(
                dict(
                    objective_before_update=initial / 100,
                    last_closure=last_value / 100,
                    full_clip_closures=calls,
                ),
                step=step,
            )
        if step in (1, 8, 32, a.steps) or step % 64 == 0:
            scores = evaluate(
                net,
                hs,
                items,
                data[0],
                dc,
                edge,
                a.out,
                str(step),
                7050,
                step == a.steps,
            )
            swanlab.log(
                dict(full=scores["model_full"], hand=scores["model_hand"]), step=step
            )
            torch.save(
                dict(step=step, model=net.state_dict(), config=cfg), a.out / "last.tmp"
            )
            (a.out / "last.tmp").replace(a.out / "last.pt")
    evaluate(net, hs, items, data[0], dc, edge, a.out, str(a.steps), 107050, True)
    (a.out / "last.pt").replace(a.out / "head.pt")
    swanlab.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clip", "trunk", "decoder", "head", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--history", type=int, default=5)
    fit(p.parse_args())
