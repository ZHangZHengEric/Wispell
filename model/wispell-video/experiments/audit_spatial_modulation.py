"""Read spatial attention input modulation from saved states. CPU only."""

import sys
import torch
from torch.nn import functional as F


def metrics(state, times):
    def param(name):
        return state["visual.head.core." + name].float()

    def linear(x, name):
        return F.linear(x, param(name + ".weight"), param(name + ".bias"))

    phase = times[:, None] * 1000 * param("freq")
    t = linear(torch.cat((phase.cos(), phase.sin()), -1), "time.0")
    code = linear(F.silu(t), "time.2")
    cond = linear(F.silu(code), "mod.1").view(len(times), 2, 512)
    mod = torch.stack([param(f"blocks.{i}.modulation") for i in range(12)])
    shift, scale = (cond[:, None] + mod).unbind(2)
    qkv = torch.stack([param(f"blocks.{i}.space.qkv.weight") for i in range(12)])
    w = qkv.view(12, 3, 512, 512)
    # RMS magnitude of the linear map applied to a unit-variance input.
    # This is a weight diagnostic, independent of the observed input distribution.
    power = w.square().sum(2)
    g = 1 + scale
    effective = torch.einsum("tli,lci->tc", g.square(), power) / (512 * 12)
    return torch.stack(
        (
            g.square().mean((1, 2)).sqrt(),
            shift.square().mean((1, 2)).sqrt(),
            *effective.sqrt().unbind(-1),
        ),
        1,
    )


def main(paths):
    torch.set_num_threads(1)
    print(
        "arm",
        "step",
        "t",
        "scale_rms",
        "shift_rms",
        "q_gain",
        "k_gain",
        "v_gain",
        sep="\t",
    )
    times = torch.tensor([0.0, 0.5, 0.875])
    for path in paths:
        s = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        arm = s["config"]["manifests"][-1][1]
        values = metrics(s["model"], times)
        for t, v in zip(times, values, strict=True):
            print(arm, s["step"], t.item(), *v.tolist(), sep="\t")


if __name__ == "__main__":
    main(sys.argv[1:])
