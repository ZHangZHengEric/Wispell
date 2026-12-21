"""Isolate encoder, waveform head, and rounding effects on identical audio.

The selected arms copy exactly 2048 sound coordinates through the 4096-D token.
This check can therefore replay just the sound computations. Compare the default
prediction to the independent joint reconstruction log before using the scores.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from audit_reconstruction_target import load_checkpoint, schedule, tr
from aligned_heads import PackSound, PackedAV
from refinement_heads import AudioSlots
from consistent_sound import match_slots


def predict(net, wave, mask, matrices=None):
    if not (
        net.trunk.bypass
        and isinstance(net.fusion, PackedAV)
        and isinstance(net.audio_in, PackSound)
        and all(isinstance(m, AudioSlots) for m in (net.audio_out, net.fusion.sound))
    ):
        raise ValueError("requires exact sound slots")
    w = wave.masked_fill(~mask, 0)
    encoder = getattr(net, "wave_encoder", None)
    with torch.autocast(w.device.type, torch.bfloat16):
        codec = tr.direct_audio_waveform(net.sound, w, mask)
        signal = encoder(w).masked_fill(~mask, 0) if encoder is not None else w
        raw = net.sound.encode_blocks(signal)
        if raw.shape[-1] != 2048:
            raise ValueError("invalid sound budget")
        code = net.audio_in(raw)
        slots = net.audio_out(code)
        if code.shape[-1] != 4096 or not torch.equal(slots, net.fusion.sound(code)):
            raise ValueError("unequal soundtrack and music locations")
        plain = net.sound.decode_blocks(slots).float()
        full = net.wave_head(plain)
        bare_head = net.wave_head(codec) if encoder is not None else full
    with torch.autocast(w.device.type, enabled=False):
        precise_head = net.wave_head(plain.float())
        precise_codec = tr.direct_audio_waveform(net.sound, w, mask)
        y = encoder(w).masked_fill(~mask, 0) if encoder is not None else w
        fp_slots = net.sound.decode_blocks(net.sound.encode_blocks(y)).float()
        precise = net.wave_head(fp_slots)
        training_slots = net.sound.decode_blocks(slots.float()).float()
        training_full = net.wave_head(training_slots)
    if getattr(net, "match_sound", False):
        a = net.sound.analysis.weight
        exact = net.sound.encode_blocks(y)
        bare_head = match_slots(bare_head, slots, a)
        precise_head = match_slots(precise_head, slots, a)
        precise = match_slots(precise, exact, a)
        training_full = match_slots(training_full, slots, a)
        raw_head = full
        full = match_slots(raw_head, slots, a)
    variants = {
        "codec": codec,
        "decode_fp32": training_slots,
        "decode_head_fp32": training_full,
        "slots": plain,
        "full": full,
        "without_encoder": bare_head,
        "head_fp32": precise_head,
        "codec_fp32": precise_codec,
        "slots_fp32": fp_slots,
        "full_fp32": precise,
    }
    if getattr(net, "match_sound", False):
        variants["before_constraint"] = raw_head
    if encoder is None:
        # Use precisely the training-time regularization on both sides.
        # Compare to the undamped inverse separately, never project twice.
        a = net.sound.analysis.weight
        variants["slots_ridge"] = match_slots(plain, slots, a)
        variants["head_ridge"] = (
            full if getattr(net, "match_sound", False) else match_slots(full, slots, a)
        )
    if matrices is not None:
        if encoder is not None:
            raise ValueError("a nonlinear pre-encoder changes the waveform constraint")
        for name in ("slots", "full", "head_fp32"):
            variants[name + "_consistent"] = match_slots(
                variants[name], slots, *matrices
            )
        exact_code = net.sound.encode_blocks(w)
        for name in ("slots_fp32", "full_fp32"):
            variants[name + "_consistent"] = match_slots(
                variants[name], exact_code, *matrices
            )
    if encoder is not None:
        variants["slots_oracle_gain"] = oracle_gain(plain, w, mask)
        variants["codec_oracle_gain"] = oracle_gain(codec, w, mask)
    return variants


def oracle_gain(signal, target, mask):
    """Upper bound on scalar calibration. Uses target data, never a model score."""
    x = signal.float().unflatten(-1, (-1, 4000))
    y = target.float().view_as(x)
    keep = mask.view_as(x)
    power = (x.square() * keep).sum(-1, keepdim=True)
    dot = (x * y * keep).sum(-1, keepdim=True)
    return (x * (dot / power.clamp_min(1e-24))).flatten(1)


def terms(w, valid, pred):
    modes = list(pred)
    n = len(modes)
    y = torch.stack(list(pred.values()))
    residual = (y - w).masked_fill(~valid, 0)
    pos = torch.arange(w.size(-1), device=w.device)
    border = valid & (((pos % 125) < 5) | ((pos % 125) >= 120))
    values = dict(
        error=residual.square().sum(-1),
        power=(w.square() * valid).sum(-1).expand(n, -1),
        samples=valid.sum(-1).expand(n, -1),
        l1=residual.abs().sum(-1),
        boundary=(residual.square() * border).sum(-1),
        boundary_n=border.sum(-1).expand(n, -1),
    )
    # The same 24 kHz mono, validity masks, Hann windows and log magnitudes
    # used by the trainer. Never concatenate across source/window boundaries.
    x = torch.cat((w[None], y)).flatten(0, 1)
    for size in tr.WINDOWS:
        window = torch.hann_window(size, device=w.device)
        f = torch.stft(x.float(), size, size // 4, window=window, return_complex=True)
        mag = f.abs().log1p().unflatten(0, (n + 1, len(w)))
        diff = (mag[1:] - mag[:1]).abs()
        keep = tr.audio_windows(valid, size)
        values[f"spec{size}"] = (diff.mean(-2) * keep).sum(-1)
        values[f"frames{size}"] = keep.sum(-1).expand(n, -1)
        if size == 512:
            for key, sl in [("low", slice(0, 128)), ("high", slice(128, None))]:
                values[key] = (diff[:, :, sl].mean(-2) * keep).sum(-1)
    table = (
        torch.stack([a.double() for a in values.values()], -1).transpose(0, 1).tolist()
    )
    return [
        {
            name: dict(zip(values, row, strict=True))
            for name, row in zip(modes, entry, strict=True)
        }
        for entry in table
    ]


def describe(t):
    spec = np.mean(
        [t[f"spec{s}"] / t[f"frames{s}"] for s in tr.WINDOWS if t[f"frames{s}"]]
    )
    l1 = t["l1"] / t["samples"]
    return dict(
        snr=10 * math.log10(t["power"] / max(t["error"], 1e-24)),
        l1=l1,
        log_spectrum=spec,
        objective=l1 + 0.1 * spec,
        low=t["low"] / t["frames512"],
        high=t["high"] / t["frames512"],
        edge_rmse=math.sqrt(t["boundary"] / t["boundary_n"]),
        middle_rmse=math.sqrt(
            max(0, t["error"] - t["boundary"]) / (t["samples"] - t["boundary_n"])
        ),
    )


def summarize(rows):
    result = {}
    for kind in ("av", "music"):
        subset = [r for r in rows if r["kind"] == kind]
        sources = defaultdict(lambda: defaultdict(Counter))
        for r in subset:
            for name, values in r["terms"].items():
                sources[r["id"]][name].update(values)
        if not sources:
            raise ValueError("missing sound modality")
        scores = {}
        modes = subset[0]["terms"].keys()
        for name in modes:
            total = Counter()
            for v in sources.values():
                total.update(v[name])
            scores[name] = describe(total)
        rng = np.random.default_rng(4387)
        weights = rng.multinomial(
            len(sources), np.full(len(sources), 1 / len(sources)), size=2000
        )
        err = {k: np.array([v[k]["error"] for v in sources.values()]) for k in modes}
        gains = {}
        for a, b in (
            ("full", "slots"),
            ("full", "codec"),
            ("head_fp32", "full"),
            ("full_fp32", "slots_fp32"),
            ("full", "without_encoder"),
            ("full", "slots_oracle_gain"),
            ("full", "codec_oracle_gain"),
            ("decode_head_fp32", "decode_fp32"),
            ("head_ridge", "slots_ridge"),
            ("slots_ridge", "slots"),
            ("full", "before_constraint"),
            ("full", "slots_consistent"),
            ("full_consistent", "slots_consistent"),
            ("full_consistent", "full"),
            ("head_fp32_consistent", "slots_consistent"),
            ("full_fp32_consistent", "slots_fp32_consistent"),
        ):
            if a not in err or b not in err:
                continue

            def db(den, num):
                return 10 * np.log10(den.clip(1e-24) / num.clip(1e-24))

            boost = db(weights @ err[b], weights @ err[a])
            gains[a + "-" + b] = [
                scores[a]["snr"] - scores[b]["snr"],
                *np.quantile(boost, [0.025, 0.975]),
                int((err[a] < err[b]).sum()),
            ]
        result[kind] = dict(
            sources=len(sources),
            windows=len(subset),
            blocks=sum(r["n"] for r in subset),
            scores=scores,
            gains=gains,
        )
    return result


def decode(span):
    (item,), _ = tr.prepare([span])
    kind, row, start, n, w, m = item
    if m.any():
        return (
            dict(
                kind="music" if kind == "music" else "av",
                id=row["id"],
                start=start,
                n=n,
            ),
            w,
            m,
        )


def batches(examples):
    pending = defaultdict(list)
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            chunk = []
            for _ in range(128):
                span = next(examples, None)
                if span is None:
                    break
                chunk.append(span)
            if not chunk:
                break
            for item in pool.map(decode, chunk):
                if item is None:
                    continue
                buf = pending[item[0]["n"]]
                buf.append(item)
                if len(buf) == 16:
                    yield list(buf)
                    buf.clear()
        for buf in pending.values():
            if buf:
                yield buf


@torch.inference_mode()
def measure(net, args, meta, whole):
    scope = "whole" if whole else "matched"
    file = Path(f"sound-{meta['arm']}-{meta['step']}-{scope}.jsonl")
    matrices = None
    if not hasattr(net, "wave_encoder"):
        a = net.sound.analysis.weight.detach().float()
        matrices = (a, torch.linalg.pinv(a.double()).float())
    spans = (s for s, _ in schedule(args, whole) if s[0] != "image")
    rows = []
    with file.open("x") as out:
        for j, batch in enumerate(batches(spans)):
            labels, w, m = zip(*batch, strict=True)
            w = torch.cat(w).cuda()
            m = torch.cat(m).cuda()
            for label, v in zip(
                labels, terms(w, m, predict(net, w, m, matrices)), strict=True
            ):
                row = dict(**label, terms=v)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=out)
            if j % 64 == 63:
                print("windows", len(rows), flush=True)
                out.flush()
    return dict(**meta, scope=scope, results=summarize(rows))


if __name__ == "__main__":
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--whole", action="store_true")
    opt, rest = flags.parse_known_args()
    model, argv, meta = load_checkpoint(rest)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(json.dumps(measure(model, argv, meta, opt.whole), allow_nan=False))
