"""Held-out mixed reconstruction under controlled changes of context and noise."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from aligned_heads import SPATIAL_ARMS, configure
from compare_dit_gain import SpatialEndpoint, micro, register_moe, tr, AutoConfig


class AuditEndpoint(SpatialEndpoint):
    ablation = None

    def endpoint(self, prepared, state, t):
        ctx, spatial = prepared
        if self.ablation == "two":
            if self.calls == 0:
                self.start = state
                self.condition = prepared
            self.calls += 1
        if self.ablation == "local":
            return self.local_endpoint(spatial, torch.zeros_like(spatial))
        if self.ablation == "no_raw":
            ctx = (*ctx[:-1], torch.zeros_like(ctx[-1]))
        if self.ablation == "no_state":
            # Remove state information at the patch input. For the centered
            # arm, a raw zero would inject a large negative copy of the layout.
            state = (
                t.float()[:, None, None, None] * spatial.float()
                if hasattr(self.core, "innovation_std")
                else torch.zeros_like(state)
            )
        clean = super().endpoint((ctx, spatial), state, t)
        if self.ablation == "two":
            self.final_grid = clean
        return clean

    def teacher_half(self, target):
        """One diagnostic call using the training interpolation. Never used at inference."""
        assert self.calls == 2 and self.start.shape == target.shape
        half = torch.lerp(self.start.float(), target.float(), 0.5)
        return super().endpoint(self.condition, half, half.new_full((len(half),), 0.5))


class SpatialModel(micro.MicroMedia):
    field_type = AuditEndpoint


def validation_packs(args, count):
    paths = [Path(args[i]) for i in (3, 5, 7, 9)]
    sources = []
    rng = random.Random(2073)
    for path in paths:
        d = json.loads(path.read_text())
        rows = d["validation"]
        assert not {r["id"] for r in rows} & {r["id"] for r in d["train"]}
        rng.shuffle(rows)
        sources.append([dict(row, file=str(path.parent / row["file"])) for row in rows])
    # Exactly 128 positions. No clip contributes more than one span per pack.
    for j in range(count):
        spans = []
        for rows, k, n, kind in zip(
            sources, [8, 4, 23, 3], [1, 4, 4, 4], ["image", "music", "video", "video"]
        ):
            for index in range(j * k, (j + 1) * k):
                row = rows[index % len(rows)]
                start = row.get("start_block", 0) + n * (index // len(rows))
                spans.append((kind, row, start, n))
        rng.shuffle(spans)
        assert sum(n for _, _, _, n in spans) == 128
        yield spans


def swap(hidden, items):
    # Swap whole spans within a modality, retaining the same time offsets.
    result = hidden.clone()
    start = 0
    groups = {}
    for kind, row, _, n, _, mask in items:
        key = (kind, n, bool(mask is not None and mask.any()))
        groups.setdefault(key, []).append((row["id"], slice(start, start + n)))
        start += n
    for spans in groups.values():
        assert len(spans) > 1 and len({i for i, _ in spans}) == len(spans)
        for (_, dst), (_, src) in zip(spans, spans[1:] + spans[:1]):
            result[dst] = hidden[src]
    return result


@torch.no_grad()
def evaluate(net, args, count, quick=False):
    sums = {}

    def record(key, err, power):
        row = sums.setdefault(key, [0, 0])
        row[0] += float(err)
        row[1] += float(power)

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
            obs, types = torch.cat(tokens), torch.cat(tags)
            hidden = net.trunk(obs, types)
            reset = torch.cat([net.trunk(t, u) for t, u in zip(tokens, tags)])
            shuffled = swap(hidden, items)
            # Re-encode the same AV spans separately. Keep non-AV positions in
            # place, use each branch's normal tags, and compare identical targets.
            alternatives = {}
            for branch in ("picture", "audio"):
                singles = []
                for token, tag, (x, _, wave, mask) in zip(tokens, tags, inputs):
                    if not tag.eq(2).any():
                        singles.append((token, tag))
                    elif branch == "picture":
                        singles.append(
                            net.observed("video", x, wave, torch.zeros_like(mask))
                        )
                    else:
                        singles.append(
                            net.observed(
                                "music", None, wave.masked_fill(~mask, 0), mask
                            )
                        )
                features, ids = zip(*singles)
                alternatives[branch] = net.trunk(torch.cat(features), torch.cat(ids))
            off = 0
            for (kind, _, _, n, *_), (x, refs, w, m) in zip(items, inputs):
                sl = slice(off, off + n)
                seed = 42345 + 128 * i + off
                off += n
                label = ("av" if m.any() else "silent") if kind == "video" else kind
                if kind != "image" and m.any():
                    direct = tr.direct_audio_waveform(net.sound, w, m)
                    power = w[m].square().sum()
                    record(label + "/snr/codec", (direct - w)[m].square().sum(), power)
                    if hasattr(net.audio_out, "idx"):
                        slot_code = hidden[sl].index_select(-1, net.audio_out.idx)
                        raw_audio = net.sound.decode_blocks(slot_code[None]).float()
                        record(
                            label + "/snr/slots",
                            (raw_audio - w)[m].square().sum(),
                            power,
                        )
                    if label == "av":
                        single, _ = net.reconstruct_music(
                            w, block_condition=alternatives["audio"][sl]
                        )
                        record(
                            "av/snr/separate",
                            (single.float() - w)[m].square().sum(),
                            power,
                        )
                first = None
                variants = [
                    ("one", 1, hidden),
                    ("two", 2, hidden),
                    ("four", 4, hidden),
                    ("eight", 8, hidden),
                    ("sixteen", 16, hidden),
                    ("new_noise", 8, hidden),
                    ("swap", 8, shuffled),
                    ("bypass", 8, obs),
                    ("reset_span", 8, reset),
                ]
                if label == "av":
                    variants.append(("separate", 8, alternatives["picture"]))
                if quick:
                    variants = [v for v in variants if v[0] in ("two", "eight")]
                if hasattr(net.visual.head, "local_endpoint"):
                    variants += [
                        ("local", 1, hidden),
                        ("no_raw", 2, hidden),
                        ("no_state", 2, hidden),
                    ]
                elif getattr(net.visual.head, "full_condition", False):
                    variants += [("no_raw", 2, hidden), ("no_state", 2, hidden)]
                for key, steps, h in variants:
                    block = h[sl]
                    net.visual.head.steps = steps
                    net.visual.head.ablation = key
                    net.visual.head.calls = 0
                    noise = seed + (100000 if key == "new_noise" else 0)
                    snd = None
                    if kind == "music":
                        if key not in ("eight", "swap", "bypass", "reset_span"):
                            continue
                        snd, _ = net.reconstruct_music(w, block_condition=block)
                    elif kind == "image":
                        rec, pred = net.reconstruct_image(
                            x,
                            block_condition=block,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(noise),
                        )
                        gt = tr.rgb(x[:, None])
                    else:
                        rec, pred, snd = net(
                            x,
                            w,
                            torch.zeros_like(m) if key == "separate" else m,
                            noise,
                            sample=True,
                            block_condition=block,
                        )
                        gt = tr.rgb(x[1:])
                    if (
                        snd is not None
                        and m.any()
                        and key in ("eight", "swap", "bypass", "reset_span")
                    ):
                        record(
                            label + "/snr/" + key,
                            (snd.float() - w)[m].square().sum(),
                            w[m].square().sum(),
                        )
                    if kind == "music":
                        continue
                    y = pred.float().clamp(0, 1)
                    record(label + "/psnr/" + key, (y - gt).square().sum(), gt.numel())
                    if key == "two":
                        target = (
                            net.visual.encode_target_grid(x)
                            if kind == "image"
                            else net.visual.encode(x[1:])
                        )
                        oracle = net.visual.head.teacher_half(target)
                        z = (
                            net.visual.decode(oracle, *gt.shape[-2:])
                            .float()
                            .clamp(0, 1)
                        )
                        record(
                            label + "/psnr/teacher_half",
                            (z - gt).square().sum(),
                            gt.numel(),
                        )
                        if hasattr(net.visual.head, "local_endpoint"):
                            head = net.visual.head
                            spatial = head.condition[1]
                            base = head.local_endpoint(
                                spatial, torch.zeros_like(spatial)
                            )
                            err = target.float() - base
                            change = head.final_grid - base
                            record(label + "/raw/dot", (change * err).sum(), 1)
                            record(label + "/raw/d2", change.square().sum(), 1)
                            record(label + "/raw/e2", err.square().sum(), 1)
                        del (
                            net.visual.head.condition,
                            net.visual.head.final_grid,
                            net.visual.head.start,
                        )
                    if kind == "video" and key in ("two", "local", "eight"):
                        delta = gt.diff(dim=0)
                        active = delta.abs().mean(1) > 10 / 255
                        record(
                            label + "/motion/" + key,
                            (y[1:] - gt[1:]).square().mean(1)[active].sum(),
                            active.sum(),
                        )
                        record(
                            label + "/delta_snr/" + key,
                            (y.diff(dim=0) - delta).square().sum(),
                            delta.square().sum(),
                        )
                    if key == "eight":
                        first = y
                        record(
                            label + "/psnr/codec",
                            (rec.float().clamp(0, 1) - gt).square().sum(),
                            gt.numel(),
                        )
                    elif key == "new_noise":
                        record(
                            label + "/noise_rms", (y - first).square().sum(), gt.numel()
                        )
        print("processed", i + 1, flush=True)
    scores = {
        k: (
            255 * math.sqrt(e / p)
            if k.endswith("noise_rms")
            else 10 * math.log10(p / max(e, 1e-20))
        )
        for k, (e, p) in sums.items()
        if p > 0 and "/raw/" not in k
    }
    for label in ("image", "av", "silent"):
        if label + "/raw/d2" not in sums:
            continue
        dot, d2, e2 = [sums[label + "/raw/" + key][0] for key in ("dot", "d2", "e2")]
        if d2 > 0 and e2 > 0:
            scores[label + "/change_cos"] = dot / math.sqrt(d2 * e2)
            scores[label + "/change_ratio"] = math.sqrt(d2 / e2)
            scores[label + "/oracle_gain"] = dot / d2
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packs", type=int, default=8)
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--initial-arm", choices=SPATIAL_ARMS, help="Override only for --initial"
    )
    p.add_argument(
        "--initial",
        action="store_true",
        help="Rebuild the common initial model using the checkpoint's config",
    )
    a = p.parse_args()
    if a.initial_arm and not a.initial:
        p.error("--initial-arm requires --initial")
    register_moe()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    args = json.loads(Path("train_args.json").read_text())
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    arm = a.initial_arm or state["config"]["manifests"][-1][1]
    assert arm in SPATIAL_ARMS
    torch.manual_seed(state["config"]["seed"])
    net = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    if a.initial:
        import hashlib

        digest = hashlib.sha256()
        for key, value in net.state_dict().items():
            digest.update(key.encode())
            digest.update(value.contiguous().numpy().tobytes())
        print("initial_model", digest.hexdigest(), flush=True)
    if arm != "spatial":
        configure(net, arm)
    if not a.initial:
        net.load_state_dict(state["model"])
    net = net.eval().requires_grad_(False).cuda()
    scores = evaluate(net, args, a.packs, a.quick)
    result = dict(
        arm=arm, step=0 if a.initial else state["step"], packs=a.packs, scores=scores
    )
    print(json.dumps(result, allow_nan=False), flush=True)
