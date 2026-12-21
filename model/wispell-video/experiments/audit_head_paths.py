"""Separate spatial, raw and audio projection paths without changing checkpoint weights."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from audit_spatial_validation import (
    SpatialModel,
    validation_packs,
    tr,
    register_moe,
    AutoConfig,
)
from compare_dit_gain import SpatialEndpoint


def left_inverse(matrix):
    a = matrix.float()
    return torch.linalg.solve(a.T @ a, a.T)


class ProbeEndpoint(SpatialEndpoint):
    mode = "full"

    def endpoint(self, prepared, state, t):
        ctx, spatial = prepared
        if self.mode == "spatial":
            return spatial.float()
        if self.mode == "no_spatial":
            spatial = torch.zeros_like(spatial)
        if self.mode == "no_raw":
            ctx = (*ctx[:-1], torch.zeros_like(ctx[-1]))
        if self.mode == "no_state":
            state = torch.zeros_like(state)
        return super().endpoint((ctx, spatial), state, t)


class ProbeModel(SpatialModel):
    field_type = ProbeEndpoint


@torch.inference_mode()
def run(net, args, packs):
    sums = {}

    def record(key, x, y):
        e, p = sums.get(key, (0.0, 0.0))
        sums[key] = e + float(x), p + float(y)

    def sound(label, method, z, w, m):
        wave = net.sound.decode_blocks(z[None]).float()
        record(
            label + "/snr/" + method, (wave - w)[m].square().sum(), w[m].square().sum()
        )

    mu = left_inverse(net.audio_in.weight)
    joint = left_inverse(net.fusion.encode.weight[:, 4096:])
    for i, spans in enumerate(validation_packs(args, packs)):
        items, _ = tr.prepare(spans)
        inputs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            tokens, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, inputs)
                )
            )
            obs, types = torch.cat(tokens), torch.cat(tags)
            h = net.trunk(obs, types)
            offset = 0
            for (kind, _, _, n, *_), (x, refs, w, m) in zip(items, inputs):
                seed = 42345 + 128 * i + offset
                block = h[offset : offset + n]
                code = obs[offset : offset + n]
                offset += n
                label = ("av" if m.any() else "silent") if kind == "video" else kind
                if kind != "image" and m.any():
                    z = net.sound.encode_blocks(w.masked_fill(~m, 0))[0]
                    proj = net.audio_out if kind == "music" else net.fusion.sound
                    inv = mu if kind == "music" else joint
                    sound(label, "codec", z, w, m)
                    sound(label, "full", proj(block), w, m)
                    sound(label, "no_trunk", proj(code), w, m)
                    sound(label, "inverse", F.linear(block, inv), w, m)
                    sound(label, "inverse_no_trunk", F.linear(code, inv), w, m)
                    if kind == "video":
                        a = F.linear(z, net.fusion.encode.weight[:, 4096:])
                        sound(label, "no_picture_no_trunk", proj(a), w, m)
                        sound(
                            label, "inverse_no_picture_no_trunk", F.linear(a, inv), w, m
                        )
                        v = proj(code - a)
                        record(
                            "av/picture_leakage",
                            net.sound.decode_blocks(v[None]).float()[m].square().sum(),
                            w[m].square().sum(),
                        )
                if kind == "music":
                    continue
                for mode in ["full", "spatial", "no_spatial", "no_raw", "no_state"]:
                    net.visual.head.mode = mode
                    net.visual.head.steps = 2 if mode != "spatial" else 1
                    if kind == "image":
                        _, pred = net.reconstruct_image(
                            x,
                            block_condition=block,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                        gt = tr.rgb(x[:, None])
                    else:
                        _, pred, _ = net(
                            x, w, m, seed, sample=True, block_condition=block
                        )
                        gt = tr.rgb(x[1:])
                    record(
                        label + "/psnr/" + mode,
                        (pred.float().clamp(0, 1) - gt).square().sum(),
                        gt.numel(),
                    )
        print("pack", i + 1, flush=True)
    return {k: 10 * math.log10(p / max(1e-20, e)) for k, (e, p) in sums.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=8)
    a = p.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    register_moe()
    net = ProbeModel(AutoConfig.from_pretrained(".", local_files_only=True))
    ck = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    assert ck["config"]["manifests"][-1][1] == "spatial"
    net.load_state_dict(ck["model"])
    scores = run(
        net.eval().requires_grad_(False).cuda(),
        json.loads(Path("train_args.json").read_text()),
        a.packs,
    )
    print(
        json.dumps(dict(step=ck["step"], packs=a.packs, scores=scores), allow_nan=False)
    )
