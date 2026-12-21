"""Measure visual codec loss gradients from four sequential packs, without optimizer updates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import torch
from lpips import LPIPS
from temporal_media import TemporalAVReconstructor
from train_mixed_reconstruction import (
    MediaPacks,
    load_cpu_pack,
    stage_inputs,
    shared_codec_positions,
    direct_spans,
    span_losses,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("perceptual_cache")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    torch.hub.set_dir(args.perceptual_cache)
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    c = ck["config"]
    net = TemporalAVReconstructor(attention_residuals=c["attention_residuals"])
    net.load_state_dict(ck["model"])
    net.cuda().train().requires_grad_(False)
    v = net.visual
    v.train_one_jump = True
    params = [v.analysis, v.synthesis, *v.decoder.parameters()]
    for x in params:
        x.requires_grad_(True)
    metric = LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    packs = MediaPacks(
        [(k, f) for k, f, _ in c["manifests"]],
        c["length"],
        c["span"],
        c["seed"],
        c.get("image_repeat", 1),
    )
    packs.shuffle_sources_after = c.get("shuffle_sources_after")

    def zeros():
        return [torch.zeros_like(x) for x in params]

    sums = [zeros() for _ in range(3)]
    nv = nd = 0
    print(ck["step"])
    with ThreadPoolExecutor(3) as readers:
        for pack in range(ck["packs_seen"], ck["packs_seen"] + 4):
            items, counts, inputs = load_cpu_pack(packs, pack, c["edge"], readers)
            selected, nums = direct_spans(
                items,
                shared_codec_positions(pack * c["length"], c["length"], c["seed"]),
            )
            n = sum(counts[:2])
            d = sum(nums[:3])
            nv += n
            nd += d
            inputs = stage_inputs(inputs, "cuda")
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                obs, types = zip(
                    *(
                        net.observed(item[0], x, w, m)
                        for item, (x, _, w, m) in zip(items, inputs)
                    )
                )
                hidden = net.trunk(torch.cat(obs), torch.cat(types))
            offset = 0
            for item, data, sel in zip(items, inputs, selected):
                size = item[3]
                i = offset
                offset += size
                if item[0] == "music":
                    continue
                values = span_losses(
                    net,
                    metric,
                    item,
                    sel,
                    counts,
                    d,
                    c["edge"],
                    "cuda",
                    c["seed"] + pack * c["length"] + i,
                    data,
                    hidden[i:offset],
                    video_codec_loss="rgb_mse",
                    image_codec_loss="rgb_mse",
                )
                for j in range(3 if sel else 2):
                    grads = torch.autograd.grad(
                        values[j],
                        params,
                        allow_unused=True,
                        retain_graph=j < (2 if sel else 1),
                    )
                    for target, g in zip(sums[j], grads):
                        if g is not None:
                            target.add_(g, alpha=d if j == 2 else n)
            print(pack, n, d)
    print(nv, nd)
    for name, sl in [
        ("analysis", slice(0, 1)),
        ("synthesis", slice(1, 2)),
        ("decoder", slice(2, None)),
        ("all", slice(None)),
    ]:
        a, b, d = [
            torch.cat([x.flatten() for x in part[sl]]) / den
            for part, den in zip(sums, (nv, nv, nd))
        ]
        print(
            name,
            "norms flow picture direct",
            *[float(x.norm()) for x in [a, b, d]],
            "cos(main,direct)",
            float(torch.cosine_similarity(a + b, d, 0))
        )


if __name__ == "__main__":
    main()
