"""Reload stage adapters and measure surviving initial noise and within-cell detail."""

import argparse
import json
import math
from pathlib import Path

import torch
from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import build
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec


def load_field(checkpoint, tag, folder):
    net, _ = build("dit", "direct_velocity", gate_state=tag == "gate")
    ck = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    assert ck["step"] == 1024 and ck["readout"] == "direct_velocity"
    weights = ck["model"].copy()
    if tag != "baseline":
        adapter = torch.load(
            folder / f"{tag}-adapter.pt", map_location="cpu", weights_only=True
        )
        assert (
            adapter["stage"] == tag
            and Path(adapter["base"]).resolve() == checkpoint.resolve()
        )
        weights.update(adapter["parameters"])
    net.load_state_dict(weights)
    return net.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("blocks", "trunk", "decoder", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("stage", choices=("baseline", "seed", "gate"))
    args = p.parse_args()
    trunk, prefix = FrozenTrunk.load(args.trunk)
    clips = torch.load(args.blocks, weights_only=True, map_location="cpu", mmap=True)
    items = live_inputs(clips, trunk, prefix)
    net = load_field(args.checkpoint, args.stage, args.out)
    dc = DisplayCodec(args.decoder, "cuda")
    constant = torch.linalg.qr(dc.codec.basis.float().sum((2, 3))).Q
    noise = torch.zeros(2, 2, 1024, dtype=torch.float64, device="cuda")
    response = torch.zeros(3, 2, device="cuda", dtype=torch.float64)
    sse = n = 0
    for i, item in enumerate(items):
        with amp():
            cond = net.prepare(one_trunk(trunk, item), item[2])
        truth = item[3].float()
        eps1 = draw(item, 47050 + i)
        eps2 = draw(item, 97050 + i)
        for j, steps in enumerate((2, 8)):
            z1 = advance(net, cond, eps1, steps, steps)
            z2 = advance(net, cond, eps2, steps, steps)
            de = eps1 - eps2
            noise[j, 0] += (de * de).sum((0, 1, 2), dtype=torch.float64)
            noise[j, 1] += ((z1 - z2) * de).sum((0, 1, 2), dtype=torch.float64)
        eps = draw(item, 7050 + i)
        state = eps
        for j in range(8):
            t = j / 8
            time = eps.new_tensor([t])
            with amp():
                velocity = net(cond, state, time, eps)
            if j in (4, 6, 7):
                idx = (4, 6, 7).index(j)
                residual = (torch.lerp(eps, truth, t) - state).reshape(-1, 256)
                detail = (residual - (residual @ constant) @ constant.T).reshape_as(
                    state
                )
                with amp():
                    perturbed = net(cond, state + detail, time, eps)
                difference = detail + (1 - t) * (perturbed - velocity)
                response[idx, 0] += detail.square().sum(dtype=torch.float64)
                response[idx, 1] += (detail * difference).sum(dtype=torch.float64)
            state = state + velocity / 8
        gt = item[4].float() / 255
        (ys, xs), mask = hand_region(clips[i // 17], gt)
        err = (dc.decode(state)[:, :, ys, xs] - gt[:, :, ys, xs]).square().mean(1)
        sse += err[1:][mask].double().sum().item()
        n += int(mask.sum())
    hand = 10 * math.log10(n / sse)
    expected = json.loads((args.out / f"{args.stage}.json").read_text())["7050-8"][
        "hand_db"
    ]
    assert abs(hand - expected) < 0.005, (hand, expected)
    output = dict(
        stage=args.stage,
        reloaded_hand_db=hand,
        noise_gain_rms=(noise[:, 1] / noise[:, 0]).square().mean(-1).sqrt().tolist(),
        detail_projection=(response[:, 1] / response[:, 0]).tolist(),
    )
    if args.stage == "gate":
        output["gate_mean_per_time"] = net.seed_velocity.release.mean(-1).tolist()
    print(output, flush=True)
    (args.out / f"{args.stage}-diagnostics.json").write_text(
        json.dumps(output, indent=2)
    )


if __name__ == "__main__":
    main()
