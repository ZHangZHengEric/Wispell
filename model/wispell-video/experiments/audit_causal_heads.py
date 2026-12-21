"""Held-out teacher forcing, free running and matched head ablations for next-block training."""

import argparse
import json
from pathlib import Path
from collections import Counter

import torch

from audit_all_sources import sources, visual_metrics, summarize, evaluate
from causal_heads import S, data_settings, decode_future, models, prefix_inputs, tr


def free_run(net, predictor, kind, x, wave, mask, seed, steps=3):
    # Start from one observed block only. Infer future modality from this block.
    assert wave.shape[-1] == S and mask.shape == wave.shape
    assert x is None or len(x) == 2
    frames, samples = [], []
    for _ in range(steps):
        observed = net.observed(kind, x, wave, mask)
        cond = predictor([observed])[0]
        previous = x[1:] if x is not None else None
        _, y, snd = decode_future(net, kind, previous, cond, mask, seed)
        if x is not None:
            new = y[-4:].float().clamp(0, 1)
            frames.append(new)
            pixels = (new.permute(0, 2, 3, 1) * 255).round().to(x.dtype)
            x = torch.cat((x, pixels[None]))
        samples.append(snd[:, -S:].float())
        wave = torch.cat((wave, samples[-1]), dim=-1)
        mask = torch.cat((mask, mask[:, -S:]), dim=-1)
    return torch.cat(frames) if frames else None, torch.cat(samples, dim=-1)


def sound_scores(pred, target, valid):
    counts = [0, 0, 0, int(valid.sum())] + [
        int(tr.audio_windows(valid, k).sum()) for k in tr.WINDOWS
    ]
    delta = (pred.float() - target)[valid]
    return dict(
        err=float(delta.square().sum()),
        power=float(target[valid].square().sum()),
        output_power=float(pred.float()[valid].square().sum()),
        l1=float(delta.abs().mean()),
        loss=float(tr.audio_terms(pred.float(), target, valid, counts)),
    )


def causal_check(net, predictor, kind, loaded, seed):
    # Perturb both a later observation and another item of the same batch.
    a = net.observed(*prefix_inputs(kind, loaded))
    x, refs, w, m = loaded
    w = w.clone()
    w[:, -2 * S :] = 0.7
    if x is not None:
        x = x.clone()
        x[-2:] = 255 - x[-2:]
    b = net.observed(*prefix_inputs(kind, (x, refs, w, m)))
    c0 = predictor([a, a])[0]
    c1 = predictor([b, b])[0]
    torch.testing.assert_close(c0[:-1], c1[:-1], rtol=0, atol=0)
    if torch.equal(c0[-1], c1[-1]):
        raise AssertionError("causal check did not disturb the final position")
    if x is not None:
        y0 = decode_future(net, kind, loaded[0][1:-1], c0, m[:, :-S], seed)[1]
        y1 = decode_future(net, kind, x[1:-1], c1, m[:, :-S], seed)[1]
        torch.testing.assert_close(y0[:-4], y1[:-4], rtol=0, atol=0)


def forecast_rows(net, predictor, args, lp, limit, rollout):
    checked = set()
    for i, spans in enumerate(sources(args)):
        if i >= limit:
            break
        items, _ = tr.prepare([s for s in spans if s[0] != "image"])
        inputs = [tr.load_span(item, 192, "cuda") for item in items]
        with torch.autocast("cuda", torch.bfloat16):
            encoded = [
                net.observed(*prefix_inputs(item[0], xs))
                for item, xs in zip(items, inputs)
            ]
            conditions = predictor(encoded)
        for j, (item, xs, cond) in enumerate(
            zip(items, inputs, conditions, strict=True)
        ):
            kind, _, start, n, *_ = item
            assert n == 4
            x, refs, w, mask = xs
            seed = 45211 + 128 * i + 4 * j
            label = kind if kind == "music" else ("av" if mask.any() else "silent")
            row = dict(label=label, seed=seed, start=start)
            ctl = {}
            with torch.autocast("cuda", torch.bfloat16):
                if label not in checked:
                    causal_check(net, predictor, kind, xs, seed)
                    checked.add(label)
                prev = x[1:-1] if x is not None else None
                _, y, a = decode_future(
                    net, kind, prev, cond, mask[:, :-S], seed, controls=ctl
                )
                if prev is not None:
                    _, no_condition, _ = decode_future(
                        net, kind, prev, torch.zeros_like(cond), mask[:, :-S], seed
                    )
                if rollout:
                    fy, fa = free_run(
                        net,
                        predictor,
                        kind,
                        None if x is None else x[:2],
                        w[:, :S],
                        mask[:, :S],
                        seed,
                    )
            if prev is not None:
                gt = tr.rgb(x[2:])
                picture = dict(
                    hold=tr.rgb(prev[:, -1:].expand(-1, 4, -1, -1, -1)),
                    no_condition=no_condition,
                    projector=ctl["projector"],
                    forecast=y,
                )
                if rollout:
                    picture["free"] = fy
                for k, v in picture.items():
                    row[k] = visual_metrics(v.float().clamp(0, 1), gt, lp, True, True)
            known = mask[:, :-S].reshape(-1, S).any(-1, keepdim=True)
            valid = (mask[:, S:].reshape(-1, S) & known).reshape(1, -1)
            if valid.any():
                target = w[:, S:]
                variants = dict(
                    previous=w[:, :-S],
                    slots=ctl["slots"],
                    prediction=a,
                    zero=torch.zeros_like(target),
                )
                if rollout:
                    variants["generated"] = fa
                for k, v in variants.items():
                    row[k] = sound_scores(v, target, valid)
            yield row
        print("pack", i + 1, flush=True)
    print("causal_check", sorted(checked), flush=True)


def summarize_ar(rows):
    import math

    out = {}
    for label in ("av", "silent", "music"):
        for mode in (
            "hold",
            "no_condition",
            "projector",
            "forecast",
            "free",
            "previous",
            "slots",
            "prediction",
            "zero",
            "generated",
        ):
            stats = [r[mode] for r in rows if r["label"] == label and mode in r]
            if not stats:
                continue
            c = Counter()
            for r in stats:
                c.update(r)
            k = label + "/" + mode + "/"

            def db(p, e):
                return 10 * math.log10(max(p, 1e-20) / max(e, 1e-20))

            out[k + "count"] = len(stats)
            if c["pixels"]:
                out[k + "psnr"] = db(c["pixels"], c["err"])
                out[k + "motion_psnr"] = db(c["motion_n"], c["motion_err"])
                out[k + "detail_snr"] = db(c["power"], c["detail_err"])
                out[k + "picture"] = c["picture"] / len(stats)
            else:
                out[k + "snr"] = db(c["power"], c["err"])
                out[k + "rms_ratio"] = math.sqrt(
                    c["output_power"] / max(1e-20, c["power"])
                )
                out[k + "l1"] = c["l1"] / len(stats)
                out[k + "audio"] = c["loss"] / len(stats)
    return out


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    args, _ = data_settings()
    torch.hub.set_dir(args[1])
    net, predictor, _, source_step = models(a.source)
    step = 0
    policy = "initial"
    if a.ar:
        state = torch.load(a.ar, weights_only=True, mmap=True, map_location="cpu")
        assert Path(state["ar"]["source"]) == a.source.resolve()
        policy = "plain" if state["ar"]["forecast_only"] else "guarded"
        for k, v in net.state_dict().items():
            if k.startswith(
                (
                    "sound.",
                    "visual.analysis",
                    "visual.synthesis",
                    "visual.decoder.",
                    "wave_encoder.",
                    "reader.",
                    "compress.",
                )
            ):
                if not torch.equal(v.cpu(), state["model"][k]):
                    raise ValueError(f"Frozen parameter changed: {k}")
        predictor.load_state_dict(state["predictor"])
        net.load_state_dict(state["model"])
        step = state["step"]
    net.eval()
    predictor.eval()
    lp = tr.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)

    def collect(name, gen):
        out = []
        with Path(f"{policy}-{name}-{step}-{a.packs}.jsonl").open("w") as f:
            for row in gen:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                out.append(row)
        return out

    rows = collect(
        "forecast", forecast_rows(net, predictor, args, lp, a.packs, a.rollout)
    )
    result = dict(
        policy=policy,
        step=step,
        source_step=source_step,
        counts=Counter(r["label"] for r in rows),
        scores=summarize_ar(rows),
    )
    if a.reconstruction:
        anchors = collect(
            "reconstruction", evaluate(net, args, a.packs, lp, heads_only=True)
        )
        result["reconstruction"] = summarize(anchors)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--ar", type=Path)
    p.add_argument("--packs", type=int, default=15)
    p.add_argument("--rollout", action="store_true")
    p.add_argument("--reconstruction", action="store_true")
    main(p.parse_args())
