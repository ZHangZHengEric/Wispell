"""Learn waveform synthesis above a frozen 2048-coordinate audio codec."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math

import torch
from audit_all_sources import sources
from causal_heads import data_settings, tr, S
from refinement_heads import WaveHead
from still_and_sound import PatchAudioReconstructor


def read_audio(span):
    kind, row, start, n = span
    if kind == "music":
        w = tr.read_music_blocks(row["file"], start, n)
        return kind, w, torch.ones_like(w, dtype=torch.bool)
    w, mask = tr.aligned_audio(Path(row["file"]), start, n)
    return "av", w, mask


def batch(spans, readers):
    stream = [s for s in spans if s[0] != "image"]
    return [(k, w, m) for k, w, m in readers.map(read_audio, stream) if m.any()]


def tensors(items):
    return tuple(torch.cat([r[i].reshape(-1, S) for r in items]).cuda() for i in (1, 2))


def estimate(codec, head, w, m, analysis=None):
    with torch.autocast("cuda", torch.bfloat16):
        processed = analysis(w.masked_fill(~m, 0)) if analysis is not None else w
        raw = tr.direct_audio_waveform(codec, processed, m)
        return raw, head(raw)


@torch.inference_mode()
def evaluate(codec, head, items, analysis=None):
    result = {}
    for label in ("music", "av"):
        total = Counter()
        group = [r for r in items if r[0] == label]
        for ix in range(0, len(group), 16):
            w, m = tensors(group[ix : ix + 16])
            a, b = estimate(codec, head, w, m, analysis)
            with torch.autocast("cuda", torch.bfloat16):
                direct = tr.direct_audio_waveform(codec, w, m)
            total.update(
                power=float(w[m].square().sum()),
                codec=float((direct - w)[m].square().sum()),
                slots=float((a - w)[m].square().sum()),
                err=float((b - w)[m].square().sum()),
                l1=float((b - w)[m].abs().sum()),
                direct_l1=float((direct - w)[m].abs().sum()),
            )
        result[label + "/sources"] = len(group)
        for metric in ("slots", "err", "codec"):
            result[label + "/" + metric + "_snr"] = 10 * math.log10(
                total["power"] / total[metric]
            )
        result[label + "/l1_reduction"] = 1 - total["l1"] / total["direct_l1"]
    return result


def train(a):
    torch.manual_seed(1981)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    args, packs = data_settings()
    original = torch.load(a.codec, map_location="cpu", weights_only=True, mmap=True)
    assert (
        original["step"] == 1024
        and original["config"]["manifests"][-1][1] == "frame_direct"
    )
    codec = PatchAudioReconstructor()
    codec.load_state_dict(
        {k[6:]: v for k, v in original["model"].items() if k.startswith("sound.")}
    )
    codec = codec.cuda().eval().requires_grad_(False)
    head = WaveHead().cuda()
    analysis = WaveHead().cuda() if a.analysis else None
    params = list(head.parameters())
    if analysis is not None:
        params.extend(analysis.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, fused=True)
    a.out.mkdir(parents=True, exist_ok=False)
    with (
        ThreadPoolExecutor(max_workers=3) as readers,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        validation = batch((span for pack in sources(args) for span in pack), readers)
        print(0, json.dumps(evaluate(codec, head, validation, analysis)), flush=True)
        future = pool.submit(batch, packs.pack(0), readers)
        for i in range(1, 1025):
            items = future.result()
            if i < 1024:
                future = pool.submit(batch, packs.pack(i), readers)
            w, m = tensors(items)
            counts = [0, 0, 0, m.sum()] + [
                int(tr.audio_windows(m, k).sum()) for k in tr.WINDOWS
            ]
            opt.zero_grad(set_to_none=True)
            raw, pred = estimate(codec, head, w, m, analysis)
            # Keep waveform and spectral supervision. Add a level-normalized
            # waveform term to retain quiet detail in heterogeneous batches.
            scale = w.square().mean(1, keepdim=True).sqrt().clamp_min(0.005)
            loss = (
                tr.audio_terms(pred.float(), w, m, counts)
                + 0.02 * ((pred - w).abs() / scale)[m].mean()
            )
            if analysis is not None:
                # Keep the intermediate codec representation useful on its own.
                loss = loss + 0.2 * (raw - w).abs()[m].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = (
                5e-4 * min(i / 64, 1) * (0.55 + 0.45 * math.cos(math.pi * i / 1024))
            )
            opt.step()
            row = {"step": i, "loss": float(loss.detach()), "blocks": len(w)}
            if i % 128 == 0:
                row.update(evaluate(codec, head, validation, analysis))
                tr.atomic_save(
                    dict(
                        step=i,
                        codec=codec.state_dict(),
                        head=head.state_dict(),
                        analysis=analysis.state_dict()
                        if analysis is not None
                        else None,
                        optimizer=opt.state_dict(),
                        source=str(a.codec.resolve()),
                    ),
                    a.out / "checkpoint.pt",
                )
            with (a.out / "metrics.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            if i % 32 == 0:
                print(i, json.dumps(row), flush=True)


def assemble(visual, wave, path):
    source = torch.load(visual, map_location="cpu", weights_only=True, mmap=True)
    audio = torch.load(wave, map_location="cpu", weights_only=True, mmap=True)
    assert audio["step"] == source["step"] == 1024
    assert source["config"]["manifests"][-1][1] == "frame_refine"
    if path.exists():
        raise FileExistsError(path)
    model = source["model"]
    if audio.get("analysis") is not None:
        model.update({"wave_encoder." + k: v for k, v in audio["analysis"].items()})
    for prefix, state in (("sound.", audio["codec"]), ("wave_head.", audio["head"])):
        assert {k.removeprefix(prefix) for k in model if k.startswith(prefix)} == set(
            state
        )
        for k, v in state.items():
            assert v.shape == model[prefix + k].shape
            model[prefix + k] = v
    tr.atomic_save(
        dict(
            model=model,
            step=1024,
            config=source["config"],
            visual_source=str(visual.resolve()),
            audio_source=str(wave.resolve()),
        ),
        path,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("codec", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--analysis", action="store_true")
    s = sub.add_parser("assemble")
    for name in ("visual", "wave", "output"):
        s.add_argument(name, type=Path)
    a = p.parse_args()
    if a.mode == "train":
        train(a)
    else:
        assemble(a.visual, a.wave, a.output)
