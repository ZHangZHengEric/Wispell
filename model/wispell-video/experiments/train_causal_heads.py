"""Joint autoregressive and reconstruction updates on the complete media manifests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import torch

from causal_heads import (
    combine,
    counts_for,
    data_settings,
    forecast_loss,
    guard_step,
    models,
    prefix_inputs,
    snapshot,
    split_items,
    tr,
)


def update(net, predictor, heads, opt, metric, batch, step, ratio, forecast_only=False):
    items, _, cpu = batch
    loaded = tr.stage_inputs(cpu, "cuda")
    anchors, future = split_items(items, step)
    if forecast_only:
        # Exactly the same next-block pairs and seeds as the protected run.
        anchors = []
    if not future:
        raise RuntimeError("no consecutive pairs in this pack")
    ac = counts_for(items, anchors, False)
    fc = counts_for(items, future, True)
    opt.zero_grad(set_to_none=True)
    rec = torch.zeros(3, device="cuda")
    pred = torch.zeros_like(rec)
    base = 1981 + 128 * (step - 1)
    offsets = []
    for item in items:
        offsets.append(base)
        base += item[3]
    for i in anchors:
        x, _, w, mask = loaded[i]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            observed, _ = net.observed(items[i][0], x, w, mask)
        losses = tr.span_losses(
            net,
            metric,
            items[i],
            (),
            ac,
            0,
            192,
            "cuda",
            offsets[i],
            loaded[i],
            observed,
            endpoint_loss="picture",
        )
        v = torch.stack((losses[0], losses[1], losses[3]))
        v.sum().backward()
        rec += v.detach()
    anchor = snapshot(heads)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        inputs = [net.observed(*prefix_inputs(items[i][0], loaded[i])) for i in future]
    with torch.autocast("cuda", torch.bfloat16):
        hidden = torch.cat(predictor(inputs))
    proxy = hidden.detach().requires_grad_()
    off = 0
    for i in future:
        item = items[i]
        count = item[3] - 1
        v = forecast_loss(
            net,
            metric,
            item[0],
            loaded[i],
            proxy[off : off + count],
            fc,
            offsets[i] + 1,
        )
        v.sum().backward()
        pred += v.detach()
        off += count
    assert off == len(hidden)
    hidden.backward(proxy.grad)
    stats = {} if forecast_only else combine(heads, anchor, ratio)
    # Clip each family independently so a hard prediction cannot suppress reconstruction.
    for name, params in {"trunk": list(predictor.parameters()), **heads}.items():
        stats[name + "/merged_norm"] = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True
        )
    if not forecast_only:
        before = {
            name: [p.detach().clone() for p in group] for name, group in heads.items()
        }
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * min(1.0, step / 128)
    opt.step()
    if not forecast_only:
        stats.update(guard_step(heads, anchor, before))
    for label, values in (("anchor", rec), ("forecast", pred)):
        for k, v in zip(("grid", "picture", "audio"), values, strict=True):
            stats[label + "/" + k] = v
    values = torch.stack(list(stats.values())).tolist()
    return dict(
        zip(stats, values), anchor_positions=sum(ac[:3]), forecast_positions=off
    )


def train(a):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    torch.backends.mha.set_fastpath_enabled(False)
    args, packs = data_settings()
    net, predictor, heads, source_step = models(a.source)
    assert source_step == a.source_step
    torch.hub.set_dir(args[1])
    metric = tr.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    groups = [{"params": predictor.parameters(), "base_lr": 1e-4}]
    for name, params in heads.items():
        groups.append({"params": params, "base_lr": 1e-4 if name == "wave" else 2e-5})
    opt = torch.optim.AdamW(groups, fused=True)
    conf = dict(
        source=str(a.source.resolve()),
        source_step=source_step,
        ratio=a.ratio,
        forecast_only=a.forecast_only,
        seed=1981,
        pack_offset=a.offset,
        manifests=packs.digests,
        positions=128,
        span=4,
    )
    a.out.mkdir(exist_ok=True, parents=True)
    ck = a.out / "checkpoint.pt"
    if a.resume:
        state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
        assert state["ar"] == conf
        net.load_state_dict(state["model"])
        predictor.load_state_dict(state["predictor"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    else:
        if any(a.out.iterdir()):
            raise FileExistsError("select a fresh directory or use --resume")
        start = 0
    print("ar", json.dumps(conf), flush=True)
    with (
        ThreadPoolExecutor(max_workers=3) as readers,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def load(i):
            return pool.submit(tr.load_cpu_pack, packs, a.offset + i, 192, readers)

        future = load(start)
        for step in range(start + 1, a.steps + 1):
            begin = time.monotonic()
            batch = future.result()
            if step < a.steps:
                future = load(step)
            row = update(
                net,
                predictor,
                heads,
                opt,
                metric,
                batch,
                step,
                a.ratio,
                a.forecast_only,
            )
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            row["seconds"] = time.monotonic() - begin
            if step % 128 == 0 or step == a.steps:
                tr.atomic_save(
                    dict(
                        model=net.state_dict(),
                        predictor=predictor.state_dict(),
                        optimizer=opt.state_dict(),
                        ar=conf,
                        step=step,
                    ),
                    ck,
                )
            text = json.dumps(dict(step=step, **row), allow_nan=False)
            with (a.out / "metrics.jsonl").open("a") as f:
                print(text, file=f)
            print(step, text, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--source-step", type=int, default=1024)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--offset", type=int, default=1024)
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--forecast-only", action="store_true")
    p.add_argument("--memory-fraction", type=float, default=0.8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 0 <= a.ratio <= 1:
        p.error("expected ratio between zero and one")
    train(a)
