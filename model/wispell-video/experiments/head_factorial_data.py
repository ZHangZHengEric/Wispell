"""Observed four-frame training blocks and the frozen Wispell time backbone."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wispell_video.model import Config, Layer, WispellVideo


class FrozenTrunk(nn.Module):
    backbone = WispellVideo.backbone

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.position = None
        self.register_buffer(
            "rotary_indices",
            torch.arange(0, config.width // config.heads, 2),
            persistent=False,
        )
        self.layers = nn.ModuleList(
            Layer(config, config.local_window if i % config.global_every else None)
            for i in range(config.layers)
        )
        self.norm = nn.RMSNorm(config.width)

    @classmethod
    def load(cls, path):
        raw = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        config = Config.from_checkpoint(raw["config"])
        assert config.width == 2048 and config.position_encoding == "rope"
        with torch.device("meta"):
            trunk = cls(config)
        weights = raw["model"]
        trunk.load_state_dict(
            {
                k: weights[k].to(device="cuda", dtype=torch.bfloat16)
                for k in trunk.state_dict()
            },
            assign=True,
        )
        trunk.rotary_indices = torch.arange(
            0, config.width // config.heads, 2, device="cuda"
        )
        prefix = weights["words.weight"][[16, 19]].to("cuda", torch.bfloat16)[None]
        return trunk.requires_grad_(False).eval(), prefix


def tensor(bits):
    return torch.from_numpy(np.array(bits, copy=True)).view(torch.bfloat16)


def prepare(root, cache, stats, dest):
    from scale_local_projection import Corpus

    corpus = Corpus(cache / "grids")
    s = torch.load(stats, map_location="cpu", weights_only=True)
    clips = []
    for idx in range(3):
        movie = torch.load(
            root.parent / "cache" / f"clip-{idx}.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        spec = movie["spec"]
        row = corpus.by_file[spec["file"]]
        start = row["offset"] + spec["first_frame"] // 4
        grids = tensor(corpus.grids[start : start + 18]).reshape(18, 36, 64, 1024)
        packet = (
            (
                tensor(corpus.codes[start : start + 18]).float()
                - s["mean"].reshape(1, 2048)
            )
            / s["std"].reshape(1, 2048).clamp_min(1e-6)
        ).clamp(-8, 8)
        assert (
            movie["target"].shape == (72, 3, 576, 1024) and torch.isfinite(packet).all()
        )
        clips.append(
            dict(
                frames=movie["target"], grids=grids, packet=packet.bfloat16(), spec=spec
            )
        )
    tmp = dest.with_suffix(".tmp")
    torch.save(clips, tmp)
    tmp.replace(dest)


@torch.no_grad()
def live_inputs(clips, trunk, prefix):
    """Save prior-only KV prefixes. The measured block itself must run through the trunk."""
    items = []
    for clip in clips:
        grids = clip["grids"].cuda()
        packets = clip["packet"].cuda()
        small = torch.nn.functional.adaptive_avg_pool2d(
            grids.permute(0, 3, 1, 2), (6, 8)
        ).permute(0, 2, 3, 1)
        _, cache = trunk.backbone(prefix)
        if len(grids) != len(packets) or len(clip["frames"]) != 4 * len(grids):
            raise ValueError("each spatial grid needs one packet and four RGB frames")
        for j in range(len(grids)):
            x = packets[j : j + 1, None]
            if j:
                history = [small[k : k + 1] for k in range(j - 1)] + [grids[j - 1 : j]]
                items.append(
                    (
                        x,
                        cache,
                        history,
                        grids[j : j + 1],
                        clip["frames"][4 * j : 4 * j + 4].cuda(),
                    )
                )
            _, cache = trunk.backbone(x, cache)
    assert len(items) == sum(len(clip["grids"]) - 1 for clip in clips)
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "stats", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.cache, args.stats, args.dest)
