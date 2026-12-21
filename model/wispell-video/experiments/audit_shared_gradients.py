"""Replay the mixed training stream at fixed weights and measure shared gradients."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import median
import argparse
import json

import torch

from audit_dit_body import load_checkpoint, tr
from refinement_heads import AudioSlots


def groups(net):
    core = net.visual.head.core
    watched = {
        "entry": tuple(core.entry.parameters()),
        "transformer": tuple(core.blocks.parameters()),
        "local": tuple(core.local.parameters()),
        "video_compress": (net.compress.weight,),
        "video_writer": tuple(net.visual.head.writer.parameters()),
        "visual_encoder": (net.visual.analysis,),
        "visual_decoder": (net.visual.synthesis, *net.visual.decoder.parameters()),
        "audio_encoder": (net.sound.analysis.weight,)
        + (
            tuple(net.wave_encoder.parameters()) if hasattr(net, "wave_encoder") else ()
        ),
        "audio_decoder": tuple(net.sound.synthesis.parameters()),
        "wave": tuple(net.wave_head.parameters()),
    }
    return {k: v for k, v in watched.items() if v}


def geometry(vectors):
    norms = {k: v.norm() for k, v in vectors.items()}
    present = {k: v for k, v in vectors.items() if norms[k] > 0}
    if not present:
        return {}
    joint = sum(present.values())
    out = {f"norm/{k}": float(norms[k]) for k in present}
    for a, b in combinations(sorted(present), 2):
        out[f"cos/{a}/{b}"] = float((present[a] @ present[b]) / (norms[a] * norms[b]))
    for name, g in present.items():
        # Negative means the combined descent direction increases this term
        # to first order. A negative pairwise cosine alone does not imply that.
        out[f"retained/{name}"] = float((g @ joint) / norms[name].square())
    return out


def add_gradients(store, term, groups, label, scales, retain_graph):
    params = [p for group in groups.values() for p in group]
    grads = iter(
        torch.autograd.grad(term, params, retain_graph=retain_graph, allow_unused=True)
    )
    for name, group in groups.items():
        pieces = []
        for p in group:
            g = next(grads)
            pieces.append((torch.zeros_like(p) if g is None else g).flatten())
        x = torch.cat(pieces)
        if label not in store[name]:
            store[name][label] = torch.zeros_like(x)
        store[name][label].add_(x, alpha=scales.get(name, 1.0))


def separate_sound(store, values, audio, cfg):
    """Keep the audio losses apart. Neither term includes the picture gradient."""
    head = cfg["audio_weight"] * values[3]
    direct = cfg["audio_weight"] * cfg["audio_direct_weight"] * values[5]
    if direct.requires_grad:
        add_gradients(store, direct, audio, "direct", {}, True)
    add_gradients(store, head, audio, "head", {}, False)


def replay(net, metric, cfg, pack_id, packed, watched, *, split_sound=False):
    items, counts, cpu = packed
    inputs = tr.stage_inputs(cpu, "cuda")
    start = pack_id * cfg["length"]
    positions = tr.shared_codec_positions(start, cfg["length"], cfg["seed"])
    selected, sample_counts = tr.direct_spans(items, positions)
    codec_scale = cfg["codec_main_scale"]
    audio = {
        k: watched[k] for k in ("wave", "audio_encoder", "audio_decoder") if k in watched
    }
    visual = {
        k: v for k, v in watched.items() if k not in audio or k == "audio_encoder"
    }
    scale = dict(
        visual_encoder=codec_scale,
        visual_decoder=codec_scale,
        audio_encoder=cfg["cross_keep"],
    )
    store = defaultdict(dict)
    offset = 0
    amounts = Counter()
    for item, loaded, chosen in zip(items, inputs, selected, strict=True):
        kind, _, _, n, _, valid = item
        sound = valid is not None and bool(valid.any())
        if split_sound and not sound:
            amounts["image" if kind == "image" else "silent"] += n
            offset += n
            continue
        x, _, w, m = loaded
        with torch.autocast("cuda", torch.bfloat16):
            # Concatenating with FP32 picture tokens promotes the music slots
            # in the mixed trainer. Reproduce that promotion for a single span.
            hidden = net.trunk(*net.observed(kind, x, w, m)).float()
        # The trunk is the identity. Backpropagating through this span alone
        # is equivalent to the corresponding slice of the packed gradient.
        values = tr.span_losses(
            net,
            metric,
            item,
            chosen,
            counts,
            sum(sample_counts[:3]),
            cfg["edge"],
            "cuda",
            cfg["seed"] + start + offset,
            loaded,
            hidden,
            audio_selection=chosen,
            selected_audio_samples=sample_counts[4],
            video_codec_loss=cfg["video_codec_loss"],
            image_codec_loss=cfg["image_codec_loss"],
        )
        offset += n
        if kind != "music":
            name = ("av" if sound else "silent") if kind == "video" else "image"
            amounts[name] += n
            # The trainer divides direct loss by codec_scale before backward
            # and scales only the visual codec parameters after backward.
            term = values[0] + values[1] + values[2] / codec_scale
            add_gradients(
                store, term, visual, "picture" if split_sound else name, scale, sound
            )
        if sound:
            name = "music" if kind == "music" else "av_audio"
            amounts[name] += int(valid.reshape(n, -1).any(-1).sum())
            if split_sound:
                separate_sound(store, values, audio, cfg)
                continue
            term = cfg["audio_weight"] * (
                values[3] + cfg["audio_direct_weight"] * values[5]
            )
            add_gradients(store, term, audio, name, {}, False)
    assert offset == cfg["length"]
    return store, amounts


def replay_stream(cfg):
    assert cfg["codec_sampling"] == "one_in_eight_all_content"
    assert cfg["world"] == 1 and not cfg.get("audio_code_weight")
    manifests = cfg["manifests"][:-1]
    packs = tr.MediaPacks(
        [(k, p) for k, p, _ in manifests],
        cfg["length"],
        cfg["span"],
        cfg["seed"],
        cfg["image_repeat"],
    )
    assert packs.digests == manifests
    packs.shuffle_sources_after = cfg["shuffle_sources_after"]
    return packs


def main(net, args, meta, state, *, split_sound=False):
    cfg = state["config"]
    assert net.trunk.bypass and cfg["trunk_parameters"] == 0
    # This is why no sound loss can update a visual parameter in this audit.
    assert isinstance(net.fusion.sound, AudioSlots) and isinstance(
        net.audio_out, AudioSlots
    )
    packs = replay_stream(cfg)
    torch.hub.set_dir(args[1])
    metric = tr.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    net.train()
    net.visual.train_one_jump = False
    watched = groups(net)
    if split_sound:
        if hasattr(net, "wave_encoder"):
            raise ValueError("the pre-encoder is not part of the direct audio codec")
        watched = {k: watched[k] for k in ("audio_encoder", "audio_decoder")}
    for tensors in watched.values():
        for t in tensors:
            t.requires_grad_(True)
    observations = defaultdict(list)
    coverage = Counter()
    start = state["packs_seen"]
    prefix = "sound-objectives" if split_sound else "conflict"
    filename = f"{prefix}-{meta['arm']}-{meta['step']}-{meta['packs']}.jsonl"
    with ThreadPoolExecutor(max_workers=3) as readers, Path(filename).open("w") as out:
        for j in range(start, start + meta["packs"]):
            packed = tr.load_cpu_pack(packs, j, cfg["edge"], readers)
            store, counts = replay(
                net, metric, cfg, j, packed, watched, split_sound=split_sound
            )
            stats = {k: geometry(g) for k, g in store.items()}
            del store
            assert not any(p.grad is not None for p in net.parameters())
            coverage.update(counts)
            print(
                json.dumps(dict(pack=j, counts=counts, stats=stats), allow_nan=False),
                file=out,
                flush=True,
            )
            for group, data in stats.items():
                for key, val in data.items():
                    observations[group + "/" + key].append(val)
            print("pack", j, counts, flush=True)
    result = {
        k: dict(n=len(v), median=median(v), negative=sum(x < 0 for x in v))
        for k, v in observations.items()
    }
    print(
        json.dumps(
            dict(**meta, start=start, counts=coverage, stats=result), allow_nan=False
        )
    )


if __name__ == "__main__":
    flags = argparse.ArgumentParser(description=__doc__)
    flags.add_argument("checkpoint", type=Path)
    flags.add_argument("--packs", type=int, default=8)
    flags.add_argument("--split-sound", action="store_true")
    opt = flags.parse_args()
    model, train_args, meta = load_checkpoint(
        [str(opt.checkpoint), "--packs", str(opt.packs)]
    )
    checkpoint = torch.load(
        opt.checkpoint, mmap=True, map_location="cpu", weights_only=True
    )
    main(model, train_args, meta, checkpoint, split_sound=opt.split_sound)
