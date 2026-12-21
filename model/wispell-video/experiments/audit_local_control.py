"""Check that deleting the DiT blocks leaves every other initial tensor intact."""

import argparse
import json
from pathlib import Path

import torch

from audit_spatial_validation import AutoConfig, SpatialModel, configure, register_moe


def compare(original, local):
    trunk = original.trunk
    if not (trunk.bypass and local.trunk.bypass):
        raise ValueError("expected direct conditions")
    full = original.visual.head.core
    reduced = local.visual.head.core
    if len(full.blocks) != 12 or len(full.local) != 4 or len(reduced.local) != 4:
        raise ValueError("invalid comparison architecture")
    if any(not p.requires_grad for p in local.parameters()):
        raise ValueError("frozen local parameter")
    full.remove_transformer()
    left, right = original.state_dict(), local.state_dict()
    if left.keys() != right.keys():
        raise ValueError("parameter or buffer set differs")
    for key in left:
        if not torch.equal(left[key], right[key]):
            raise ValueError(f"unmatched initialization for {key}")
    if list(reduced.blocks.parameters()) or reduced.memory is not None:
        raise ValueError("Transformer parameters retained")
    return dict(tensors=len(left), trainable=sum(p.numel() for p in local.parameters()))


def verify(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    cfg = state["config"]
    if cfg["trunk_parameters"] or cfg["manifests"][-1][1] != "frame_rank_motion":
        raise ValueError("expected the direct motion and rank reference")
    register_moe()
    config = AutoConfig.from_pretrained(".", local_files_only=True)

    def build(arm):
        torch.manual_seed(cfg["seed"])
        net = SpatialModel(config)
        configure(net, arm)
        if not net.visual.head.rank_image or not hasattr(
            net.visual.head, "shift_basis"
        ):
            raise ValueError("missing rank encoding or motion compensation")
        return net

    reference = build("frame_rank_motion")
    if reference.state_dict().keys() != state["model"].keys():
        raise ValueError("incompatible reference checkpoint")
    return compare(reference, build("frame_rank_local"))


if __name__ == "__main__":
    flags = argparse.ArgumentParser(description=__doc__)
    flags.add_argument("checkpoint", type=Path)
    args = flags.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify(args.checkpoint)))
