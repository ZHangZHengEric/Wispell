"""Check parameter coverage against AdamW moments for no-trunk training."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import torch

from aligned_heads import LIFT_ARMS
from audit_spatial_validation import AutoConfig, SpatialModel, configure, register_moe


def optimizer_groups(net):
    codec = [
        net.visual.analysis,
        net.visual.synthesis,
        *net.visual.decoder.parameters(),
    ]
    audio = [*net.sound.parameters(), *net.wave_head.parameters()]
    if hasattr(net, "wave_encoder"):
        audio.extend(net.wave_encoder.parameters())
    excluded = {id(p) for p in codec + audio}
    main = [p for p in net.parameters() if p.requires_grad and id(p) not in excluded]
    return main, codec, audio


def analyse(net, state):
    optimizer = state["optimizer"]
    groups = optimizer_groups(net)
    names = {id(p): name for name, p in net.named_parameters()}
    count = Counter()
    details = {}
    for params, group in zip(groups, optimizer["param_groups"], strict=True):
        for p, idx in zip(params, group["params"], strict=True):
            name = names[id(p)]
            old = state["model"][name]
            if not p.requires_grad or name in details or old.shape != p.shape:
                raise ValueError(f"Parameter mismatch: {name}")
            item = optimizer["state"].get(idx)
            if item is None:
                count["missing_state"] += 1
                details[name] = dict(steps=0, active=0, numel=p.numel())
                continue
            v = item["exp_avg_sq"]
            if (
                v.shape != p.shape
                or not torch.isfinite(v).all()
                or not torch.isfinite(old).all()
            ):
                raise ValueError(f"Invalid optimizer or model tensor: {name}")
            active = int((v > 0).sum())
            steps = int(item["step"])
            delta = float((old - p.detach()).norm())
            details[name] = dict(
                steps=steps, active=active, numel=v.numel(), change=delta
            )
            count.update(
                tensors=1,
                elements=v.numel(),
                active=active,
                changed=int(delta > 0),
                with_gradient=int(active > 0),
                partial_steps=int(steps < state["step"]),
            )
    missing = set(names.values()) - set(details)
    if missing or len(optimizer["state"]) != count["tensors"]:
        raise ValueError(f"Optimizer mismatch. Untracked weights: {sorted(missing)}")
    return dict(counts=count, tensors=details)


def main(path):
    torch.set_num_threads(1)
    register_moe()
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg = state["config"]
    arm = cfg["manifests"][-1][1]
    if arm not in LIFT_ARMS or cfg["trunk_parameters"]:
        raise ValueError("Expected an all-trainable no-trunk checkpoint")
    torch.manual_seed(cfg["seed"])
    net = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    configure(net, arm)
    data = analyse(net, state)
    data.update(step=state["step"], arm=arm)
    out = Path(f"updates-{arm}-{state['step']}.json")
    out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    details = data.pop("tensors")
    data["incomplete"] = {
        k: v
        for k, v in details.items()
        if v["active"] != v["numel"] or v["steps"] != state["step"]
    }
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    main(parser.parse_args().checkpoint)
