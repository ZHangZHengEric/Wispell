"""One deterministic validation span per source. Reuse the same noise for all comparisons."""

from collections import Counter
import json
import math
from pathlib import Path
import random

import torch
from audit_dit_body import load_checkpoint, tr
from audit_dit_quality import score
from probe_temporal_detail import demean


def sources(args):
    rng = random.Random(2073)
    still, moving = [], []
    for i, kind in [(3, "image"), (5, "music"), (7, "video"), (9, "video")]:
        path = Path(args[i])
        data = json.loads(path.read_text())
        ids = {r["id"] for r in data["validation"]}
        assert len(ids) == len(data["validation"])
        assert not ids.intersection(r["id"] for r in data["train"])
        for r in data["validation"]:
            row = dict(r, file=str(path.parent / r["file"]))
            if kind == "image":
                still.append((kind, row, 0, 1))
                continue
            size = int(r["seconds"] * 6) if kind == "music" else r["used_frames"] // 4
            start = r.get("start_block", 0)
            length = r.get("target_blocks", size - start)
            assert length >= 4
            moving.append((kind, row, start + rng.randrange(length - 3), 4))
    rng.shuffle(moving)
    rng.shuffle(still)
    while moving or still:
        pack = moving[:23]
        del moving[: len(pack)]
        n = 128 - 4 * len(pack)
        pack.extend(still[:n])
        del still[:n]
        rng.shuffle(pack)
        yield pack


def visual_metrics(y, gt, lp, video, perceptual):
    e = (y - gt).square()
    out = {"err": float(e.sum()), "pixels": gt.numel()}
    if perceptual:
        out.update(score(y, gt, lp, video))
    if video:
        active = gt.diff(dim=0).abs().mean(1) > 10 / 255
        a = demean(gt.unflatten(0, (-1, 4)))
        b = demean(y.unflatten(0, (-1, 4)))
        out.update(
            motion_err=float(e[1:].mean(1)[active].sum()),
            motion_n=int(active.sum()),
            power=float(a.square().sum()),
            detail_err=float((b - a).square().sum()),
            estimate=float(b.square().sum()),
            dot=float((a * b).sum()),
        )
    return out


class SkipTransformer(torch.nn.Module):
    def forward(self, x, cond, memory, *, spatial_bias=None):
        return x


def evaluate(net, args, limit, lp, *, heads_only=False):
    bypass = getattr(net.trunk, "bypass", False)
    head = net.visual.head
    blocks = head.core.blocks
    local = getattr(head.core, "local", None)
    skipped = torch.nn.ModuleList(SkipTransformer() for _ in blocks)
    for i, spans in enumerate(sources(args)):
        if i >= limit:
            break
        items, _ = tr.prepare(spans)
        xs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            tokens, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, xs)
                )
            )
            observed = torch.cat(tokens)
            hidden = net.trunk(observed, torch.cat(tags))
        off = 0
        for item, (x, refs, w, m) in zip(items, xs):
            kind, _, start, n, *_ = item
            h = hidden[off : off + n]
            seed = 42345 + 128 * i + off
            off += n
            video = kind == "video"
            label = ("av" if m.any() else "silent") if video else kind
            row = dict(label=label, start=start, seed=seed)
            with torch.autocast("cuda", torch.bfloat16):
                snd = None
                if kind == "music":
                    snd, _ = net.reconstruct_music(w, block_condition=h)
                else:
                    # AuditEndpoint stores the actual start noise and context of
                    # this two-step sample. Avoid re-encoding targets per variant.
                    head.ablation, head.calls, head.steps = "two", 0, 2
                    if video:
                        rec, two, snd = net(
                            x, w, m, seed, sample=True, block_condition=h
                        )
                        gt = tr.rgb(x[1:])
                    else:
                        rec, two = net.reconstruct_image(
                            x,
                            block_condition=h,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(seed),
                        )
                        gt = tr.rgb(x[:, None])
                    assert head.calls == 2
                    ctx, noise = head.condition, head.start
                    del head.start, head.condition, head.final_grid
                if snd is not None and m.any():
                    direct = tr.direct_audio_waveform(net.sound, w, m)
                    row["sound"] = {
                        "power": float(w[m].square().sum()),
                        "err": float((snd.float() - w)[m].square().sum()),
                        "codec_err": float((direct - w)[m].square().sum()),
                    }
                    if bypass:
                        mapping = net.audio_out if kind == "music" else net.fusion.sound
                        slots = h.index_select(-1, mapping.idx)
                        plain = net.sound.decode_blocks(slots[None]).float()
                        row["sound"].update(
                            slots_err=float((plain - w)[m].square().sum()),
                            slots_codec_diff=float((plain - direct)[m].square().sum()),
                            correction_power=float(
                                (snd.float() - plain)[m].square().sum()
                            ),
                            l1=float((snd.float() - w)[m].abs().mean()),
                            slots_l1=float((plain - w)[m].abs().mean()),
                        )
            if kind != "music":
                modes = [
                    ("codec", 0),
                    ("two", 2),
                    ("no_blocks", 2),
                    ("no_state", 2),
                    ("one", 1),
                    ("four", 4),
                    ("eight", 8),
                    ("sixteen", 16),
                    ("teacher_half", 0),
                    ("teacher_late", 0),
                    ("self_late", 0),
                ]
                if bypass:
                    modes.extend([("projector", 0), ("no_blocks_one", 1)])
                if local is not None:
                    modes.extend([("no_transformer", 1), ("no_local", 1)])
                if getattr(head, "use_feedback", False):
                    modes.append(("no_feedback", 2))
                for mode, steps in modes:
                    if heads_only and mode not in {
                        "codec",
                        "projector",
                        "two",
                        "no_blocks",
                        "one",
                        "no_blocks_one",
                        "no_transformer",
                        "no_feedback",
                        "no_local",
                    }:
                        continue
                    with torch.autocast("cuda", torch.bfloat16):
                        if mode == "two":
                            pred = two
                        elif mode == "projector":
                            # The learned spatial path before any state, noise,
                            # Transformer blocks, or DiT output projection.
                            pred = net.visual.decode(ctx[1], *gt.shape[-2:])
                        elif mode == "codec":
                            pred = rec
                        else:
                            head.ablation = mode
                            head.steps = steps
                            if mode in ("no_blocks", "no_blocks_one"):
                                head.core.blocks = torch.nn.ModuleList()
                            elif mode == "no_transformer":
                                head.core.blocks = skipped
                            elif mode == "no_local":
                                head.core.local = torch.nn.ModuleDict()
                            try:
                                if steps:
                                    grid = head.sample_endpoint_flow(ctx, noise)
                                    if mode == "one":
                                        first = grid
                                else:
                                    # Compare two second calls that differ only in
                                    # the availability of privileged target data.
                                    if mode == "teacher_half":
                                        target = (
                                            net.visual.encode(x[1:])
                                            if video
                                            else net.visual.encode_target_grid(x)
                                        )
                                    t = 0.5 if mode == "teacher_half" else 0.875
                                    goal = first if mode == "self_late" else target
                                    z = torch.lerp(noise.float(), goal.float(), t)
                                    grid = head.endpoint(
                                        ctx, z, z.new_full((len(z),), t)
                                    )
                                pred = net.visual.decode(grid, *gt.shape[-2:])
                            finally:
                                if mode in (
                                    "no_blocks",
                                    "no_blocks_one",
                                    "no_transformer",
                                ):
                                    head.core.blocks = blocks
                                if mode == "no_local":
                                    head.core.local = local
                    y = pred.float().clamp(0, 1)
                    row[mode] = visual_metrics(y, gt, lp, video, mode != "codec")
                head.ablation = None
            yield row
        print("pack", i + 1, flush=True)


def summarize(rows):
    scores = {}

    def db(p, e):
        return 10 * math.log10(p / max(e, 1e-20))

    for label in sorted({r["label"] for r in rows}):
        group = [r for r in rows if r["label"] == label]
        for mode in (
            "sound",
            "codec",
            "two",
            "no_blocks",
            "projector",
            "no_blocks_one",
            "no_transformer",
            "no_feedback",
            "no_local",
            "no_state",
            "one",
            "four",
            "eight",
            "sixteen",
            "teacher_half",
            "teacher_late",
            "self_late",
        ):
            if mode not in group[0]:
                continue
            prefix = f"{label}/{mode}/"
            sums = Counter()
            for row in group:
                sums.update(row[mode])
            if mode == "sound":
                scores[prefix + "snr"] = db(sums["power"], sums["err"])
                if "slots_err" in sums:
                    scores[prefix + "slots_snr"] = db(sums["power"], sums["slots_err"])
                    scores[prefix + "slots_codec_diff"] = sums["slots_codec_diff"]
                    scores[prefix + "correction_rms_ratio"] = math.sqrt(
                        sums["correction_power"] / max(sums["power"], 1e-20)
                    )
                    for metric in ("l1", "slots_l1"):
                        scores[prefix + metric] = sums[metric] / len(group)
                scores[prefix + "codec_snr"] = db(sums["power"], sums["codec_err"])
                continue
            scores[prefix + "psnr"] = db(sums["pixels"], sums["err"])
            if sums["motion_n"]:
                scores[prefix + "motion_psnr"] = db(
                    sums["motion_n"], sums["motion_err"]
                )
                scores[prefix + "detail_snr"] = db(sums["power"], sums["detail_err"])
                scores[prefix + "cos"] = sums["dot"] / math.sqrt(
                    max(1.0e-20, sums["power"] * sums["estimate"])
                )
            if mode == "codec":
                continue
            for metric in ("picture", "lpips", "ms_sttd", "temporal"):
                if metric in sums:
                    scores[prefix + metric] = sums[metric] / len(group)
            for metric in ("picture", "err"):
                scores[prefix + "wins_" + metric] = sum(
                    r[mode][metric] < r["no_blocks"][metric] for r in group
                )
    return scores


if __name__ == "__main__":
    import argparse

    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--heads-only", action="store_true")
    options, remaining = flags.parse_known_args()
    net, args, meta = load_checkpoint(remaining)
    torch.hub.set_dir(args[1])
    lp = tr.LPIPS(net="squeeze", verbose=False).to("cuda").eval().requires_grad_(False)
    rows = []
    prefix = "heads" if options.heads_only else "sources"
    path = Path(f"{prefix}-{meta['arm']}-{meta['step']}-{meta['packs']}.jsonl")
    with torch.inference_mode(), path.open("w") as f:
        for r in evaluate(net, args, meta["packs"], lp, heads_only=options.heads_only):
            rows.append(r)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
    print(
        json.dumps(
            dict(
                **meta, counts=Counter(r["label"] for r in rows), scores=summarize(rows)
            ),
            allow_nan=False,
        )
    )
