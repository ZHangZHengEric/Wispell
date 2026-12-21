"""End-to-end per-modality quality gates, including the first block of every span."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import torch

from audit_all_sources import sources
from audit_dit_body import load_checkpoint, tr

FLOOR = {"image": 27.77, "av": 34.60, "silent": 31.17}


def full_split(args):
    for i, kind in ((3, "image"), (5, "music"), (7, "video"), (9, "video")):
        path = Path(args[i])
        data = json.loads(path.read_text())
        train = {r["id"] for r in data["train"]}
        for r in data["validation"]:
            if r["id"] in train:
                raise ValueError("source shared by train and validation")
            row = dict(r, file=str(path.parent / r["file"]))
            start = r.get("start_block", 0)
            end = (
                1
                if kind == "image"
                else int(r["seconds"] * 6)
                if kind == "music"
                else r["used_frames"] // 4
            )
            count = r.get("target_blocks", end - start)
            for off in range(0, count, 4):
                yield kind, row, start + off, min(4, count - off)


def schedule(args, whole):
    if whole:
        offset = 0
        for span in full_split(args):
            yield span, 42345 + offset
            offset += span[3]
    else:
        for i, pack in enumerate(sources(args)):
            offset = 0
            for span in pack:
                yield span, 42345 + 128 * i + offset
                offset += span[3]


def decode(source):
    span, seed = source
    (item,), _ = tr.prepare([span])
    return item, seed, tr.load_span(item, 192, "cpu")


def prefetch(pool, examples):
    pending = deque()
    for example in examples:
        pending.append(pool.submit(decode, example))
        if len(pending) >= 8:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def gate(codec, psnr, label):
    threshold = max(FLOOR[label], 0.85 * codec)
    return dict(
        required=threshold,
        percent=100 * psnr / codec,
        gap=threshold - psnr,
        passes_psnr=psnr >= threshold,
    )


def report(rows):
    out = {}

    def db(p, e):
        return 10 * math.log10(p / max(e, 1e-20))

    for label in sorted({r["label"] for r in rows}):
        group = [r for r in rows if r["label"] == label]
        v = dict(
            sources=len({r["source"] for r in group}),
            spans=len(group),
            blocks=sum(r["n"] for r in group),
        )
        if label != "music":
            totals = Counter()
            for r in group:
                totals.update(r["visual"])
            psnr = db(totals["pixels"], totals["error"])
            codec = db(totals["pixels"], totals["codec"])
            v.update(psnr=psnr, codec=codec, **gate(codec, psnr, label))
            if totals["later_pixels"]:
                for key in ("first", "later"):
                    v[key] = db(totals[key + "_pixels"], totals[key])
                    v[key + "_codec"] = db(
                        totals[key + "_pixels"], totals[key + "_codec"]
                    )
                v["first_error_share"] = totals["first"] / totals["error"]
                v["last_frame_copy"] = db(totals["later_pixels"], totals["hold"])
        if label in ("av", "music"):
            t = Counter()
            for r in group:
                t.update(r["sound"])
            v.update(
                audio_snr=db(t["power"], t["error"]),
                codec_snr=db(t["power"], t["codec"]),
            )
        out[label] = v
    if set(out) != {"music", "image", "av", "silent"}:
        raise ValueError("missing modality")
    return out


def pixel_digest(y):
    pixels = y.detach().float().clamp(0, 1).contiguous().cpu().numpy()
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def project_sound(net, meta):
    """Use the measured coordinates after waveform synthesis, without retraining."""
    from refinement_heads import AudioSlots

    if (
        not getattr(net.trunk, "bypass", False)
        or not hasattr(net, "wave_head")
        or hasattr(net, "wave_encoder")
        or getattr(net, "match_sound", False)
        or not isinstance(net.audio_out, AudioSlots)
        or not isinstance(net.fusion.sound, AudioSlots)
        or not torch.equal(net.audio_out.idx, net.fusion.sound.idx)
        or not meta["step"]
    ):
        raise ValueError("expected an unconstrained trained head with raw sound slots")
    net.match_sound = True
    return dict(meta, arm=meta["arm"] + "_sound_projection")


@torch.inference_mode()
def measure(net, args, whole, stream, steps, *, hash_pixels=False):
    assert getattr(net.trunk, "bypass", False)
    net.visual.head.steps = steps
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j, (item, seed, xs) in enumerate(prefetch(pool, schedule(args, whole))):
            kind, info, start, n, _, _ = item
            ((x, refs, w, m),) = tr.stage_inputs([xs], "cuda")
            label = ("av" if m.any() else "silent") if kind == "video" else kind
            row = dict(label=label, source=info["id"], start=start, n=n, seed=seed)
            snd = None
            with torch.autocast("cuda", torch.bfloat16):
                h, _ = net.observed(kind, x, w, m)
                if h.shape != (n, 4096):
                    raise ValueError("4096-D condition mismatch")
                if kind == "music":
                    snd, _ = net.reconstruct_music(w, block_condition=h.float())
                elif kind == "image":
                    rec, y = net.reconstruct_image(
                        x,
                        block_condition=h,
                        sample=True,
                        references=refs,
                        generator=torch.Generator(device="cuda").manual_seed(seed),
                    )
                    gt = tr.rgb(x[:, None])
                else:
                    rec, y, snd = net(x, w, m, seed, sample=True, block_condition=h)
                    gt = tr.rgb(x[1:])
                if snd is not None and m.any():
                    direct = tr.direct_audio_waveform(net.sound, w, m)
                    row["sound"] = dict(
                        power=float(w[m].square().sum()),
                        error=float((snd.float() - w)[m].square().sum()),
                        codec=float((direct - w)[m].square().sum()),
                    )
            if kind != "music":
                e = (y.float().clamp(0, 1) - gt).square()
                c = (rec.float().clamp(0, 1) - gt).square()
                r = dict(pixels=gt.numel(), error=float(e.sum()), codec=float(c.sum()))
                if hash_pixels:
                    row["pixel_sha256"] = pixel_digest(y)
                if kind == "video":
                    if getattr(net.visual.head, "trajectory", False):
                        row["trajectory"] = int((h[:, 0] == -0.25).sum())
                        row["full_motion"] = int((h[:, 0] == -0.5).sum())
                    r.update(
                        first_pixels=e[:4].numel(),
                        first=float(e[:4].sum()),
                        first_codec=float(c[:4].sum()),
                        later_pixels=e[4:].numel(),
                        later=float(e[4:].sum()),
                        later_codec=float(c[4:].sum()),
                    )
                    if n > 1:
                        hold = tr.rgb(x[1:-1, -1:].expand(-1, 4, -1, -1, -1))
                        r["hold"] = float((hold - gt[4:]).square().sum())
                row["visual"] = r
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream)
            if j % 256 == 255:
                stream.flush()
                print("spans", j + 1, flush=True)
    return report(rows)


if __name__ == "__main__":
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--whole", action="store_true")
    flags.add_argument("--project-sound", action="store_true")
    flags.add_argument("--calls", type=int, default=2)
    a, rest = flags.parse_known_args()
    net, args, meta = load_checkpoint(rest)
    if a.project_sound:
        meta = project_sound(net, meta)
    tag = "whole" if a.whole else "matched"
    name = f"quality-{meta['arm']}-{meta['step']}-{tag}-{a.calls}.jsonl"
    with Path(name).open("w") as stream:
        result = measure(net, args, a.whole, stream, a.calls)
    print(
        json.dumps(
            dict(**meta, validation=tag, calls=a.calls, results=result), allow_nan=False
        )
    )
