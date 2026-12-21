"""Same weights and noise. Isolate transformer blocks and sensitivity to frame order."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import torch
from audit_spatial_validation import (
    SpatialModel,
    AutoConfig,
    register_moe,
    tr,
    validation_packs,
)
from aligned_heads import configure, SPATIAL_ARMS
from probe_temporal_detail import compare, summarize


def reverse_frames(module, args):
    x = args[0]
    return (x.unflatten(-1, (4, 256)).flip(-2).flatten(-2),)


def muted(module, inputs, output):
    return torch.zeros_like(output)


@torch.inference_mode()
def measure(net, args, count):
    stats = defaultdict(float)
    head = net.visual.head
    head.steps = 2
    core = head.core
    blocks = core.blocks
    for i, spans in enumerate(validation_packs(args, count)):
        items, _ = tr.prepare(spans)
        inputs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            tokens, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, inputs)
                )
            )
            obs = torch.cat(tokens)
            hidden = net.trunk(obs, torch.cat(tags))
            hook = net.compress.register_forward_pre_hook(reverse_frames)
            try:
                rev = [
                    net.observed("video", x, w, m)[0] if item[0] == "video" else token
                    for item, (x, _, w, m), token in zip(items, inputs, tokens)
                ]
            finally:
                hook.remove()
            reversed_hidden = net.trunk(torch.cat(rev), torch.cat(tags))
            modes = ["full", "no_blocks", "no_temporal_attn", "reverse_input"]
            if getattr(head, "full_condition", False):
                modes.append("no_trunk_or_blocks")
            if getattr(core, "separate_tokens", False):
                modes.append("first_only")
            for mode in modes:
                hooks = []
                if mode in ("no_blocks", "no_trunk_or_blocks"):
                    core.blocks = torch.nn.ModuleList()
                if mode == "first_only":
                    core.blocks = blocks[:1]
                if mode == "no_temporal_attn":
                    hooks = [
                        b.time.register_forward_hook(muted)
                        for b in blocks
                        if b.time is not None
                    ]
                offset = 0
                for (kind, _, _, n, *_), (x, refs, w, m) in zip(items, inputs):
                    stream = {
                        "reverse_input": reversed_hidden,
                        "no_trunk_or_blocks": obs,
                    }.get(mode, hidden)
                    h = stream[offset : offset + n]
                    seed = 42345 + 128 * i + offset
                    offset += n
                    if kind == "music" or (
                        kind == "image"
                        and mode in ("no_temporal_attn", "reverse_input")
                    ):
                        continue
                    if kind == "image":
                        _, pred = net.reconstruct_image(
                            x,
                            block_condition=h,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                        gt = tr.rgb(x[:, None])
                        key = kind + "/" + mode
                    else:
                        _, pred, _ = net(x, w, m, seed, sample=True, block_condition=h)
                        gt = tr.rgb(x[1:])
                        key = ("av" if m.any() else "silent") + "/" + mode
                    pred = pred.float().clamp(0, 1)
                    err = (pred - gt).square()
                    stats[key + "/err"] += float(err.sum())
                    stats[key + "/size"] += gt.numel()
                    if kind == "video":
                        compare(
                            stats,
                            key,
                            gt.unflatten(0, (n, 4)),
                            pred.unflatten(0, (n, 4)),
                        )
                        active = gt.diff(dim=0).abs().mean(1) > 10 / 255
                        stats[key + "/motion_err"] += float(
                            err[1:].mean(1)[active].sum()
                        )
                        stats[key + "/motion_size"] += float(active.sum())
                core.blocks = blocks
                for hook in hooks:
                    hook.remove()
        print("pack", i + 1, flush=True)
    scores = summarize(stats)
    for k in stats:
        if k.endswith("size"):
            scores[k[:-4] + "psnr"] = 10 * math.log10(stats[k] / stats[k[:-4] + "err"])
    return scores


def load_checkpoint(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=8)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--wave-ema", action="store_true",
                         help="Use the saved waveform average for evaluation")
    variant.add_argument("--initial-arm", choices=SPATIAL_ARMS)
    variant.add_argument("--trajectory", action="store_true",
                         help="Try a third, compact motion candidate with the same weights")
    variant.add_argument(
        "--hide-evidence",
        action="store_true",
        help="Keep the trained projector and all blocks, omit first-FFN coefficient input",
    )
    variant.add_argument(
        "--transfer-rank",
        action="store_true",
        help="Evaluate a trained pair model with shared-amplitude coding, no updates",
    )
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    register_moe()
    state = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    arm = a.initial_arm or state["config"]["manifests"][-1][1]
    torch.manual_seed(state["config"]["seed"])
    model = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    configure(model, arm)
    if not a.initial_arm:
        if "wave_encoder.phase" in state["model"] and not hasattr(model, "wave_encoder"):
            from refinement_heads import WaveHead

            model.wave_encoder = WaveHead()
        model.load_state_dict(state["model"])
        if a.trajectory:
            if arm != "frame_rank_motion":
                raise ValueError("--trajectory requires a trained frame_rank_motion model")
            model.visual.head.trajectory = True
            arm = "frame_trajectory"
        if a.wave_ema:
            from wave_ema import apply_for_evaluation

            apply_for_evaluation(model.wave_head, state)
            arm += "_wave_ema"
        if a.hide_evidence:
            if arm != "frame_evidence" or not getattr(
                model.visual.head, "use_evidence", False
            ):
                raise ValueError("--hide-evidence requires a trained frame_evidence model")
            model.visual.head.use_evidence = False
            arm = "frame_evidence_hidden"
        if a.transfer_rank:
            if arm not in ("frame_cell", "frame_sparse", "frame_motion"):
                raise ValueError("rank transfer requires the original pair layout")
            from rank_condition import install_rank

            install_rank(model)
            arm = arm.removeprefix("frame_") + "_to_rank"
    return (
        model.eval().requires_grad_(False).cuda(),
        json.loads(Path("train_args.json").read_text()),
        dict(arm=arm, step=0 if a.initial_arm else state["step"], packs=a.packs),
    )


if __name__ == "__main__":
    net, args, meta = load_checkpoint()
    print(
        json.dumps(
            dict(**meta, scores=measure(net, args, meta["packs"])), allow_nan=False
        )
    )
