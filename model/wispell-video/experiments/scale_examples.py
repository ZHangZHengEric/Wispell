"""Render only training rows selected from the real packs used for both arms."""

import json
from pathlib import Path
import torch
import numpy as np
import trial as s
from spatial_flow_trial import TrialMedia


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.16)
    a = json.load(open("../learned-av-cross10-sttd20/args.json"))
    packs = s.MediaPacks(
        [
            (k, a[i + 1])
            for k in ("image", "music", "video")
            for i, x in enumerate(a)
            if x == "--" + k
        ],
        128,
        4,
        1981,
        8,
    )
    packs.shuffle_sources_after = 0
    samples = {}
    for kind in ["video", "image"]:
        rows = [
            (row, lo, n)
            for pi in range(16)
            for k, row, lo, n in packs.pack(pi)
            if k == kind and (k == "image" or n == 4)
        ][:24]
        for i in [0, 7, 14, 21]:
            row, lo, n = rows[i]
            if kind == "image":
                image, refs = s.visual_input(row, 192, "cuda")
                samples[kind, i] = (image, refs, s.rgb(image[:, None]))
            else:
                path = Path(row["file"])
                clip = s.read_video_window(
                    path, lo, n, 192, include_previous=False
                ).cuda()
                wave, mask = [x.cuda() for x in s.aligned_audio(path, lo, n)]
                samples[kind, i] = (clip, wave, mask, s.rgb(clip[1:]))
    results = {}
    for name in ("A16", "B16", "A256", "B256"):
        net = TrialMedia(name[0]).cuda().eval()
        net.visual.decoder.channels_last_repair = True
        ck = torch.load(
            name + "/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
        )
        assert ck["step"] == 256
        net.load_state_dict(ck["model"])
        del ck
        for (k, i), (*args, gt) in samples.items():
            with torch.autocast("cuda", torch.bfloat16):
                if k == "image":
                    pred = net.reconstruct_image(
                        args[0],
                        references=args[1],
                        sample=True,
                        generator=torch.Generator(device="cuda").manual_seed(1981 + i),
                    )[1]
                else:
                    pred = net(*args, 1981 + i, sample=True)[1]
            for label, y in [("source", gt), (name, pred)]:
                results[f"{k}_{i}_{label}"] = (
                    (y.float().clamp(0, 1).permute(0, 2, 3, 1) * 255)
                    .round()
                    .byte()
                    .cpu()
                    .numpy()
                )
        del net
    np.savez_compressed("scale.npz", **results)


run()
