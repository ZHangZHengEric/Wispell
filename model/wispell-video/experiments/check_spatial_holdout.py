"""Same GPU, same dev items and timing inputs. No training or updates."""

import json
import statistics
import time
import random
from pathlib import Path
import torch
import trial as s
from spatial_flow_trial import TrialMedia


@torch.inference_mode()
def run():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.32)
    args = json.load(open("../learned-av-cross10-sttd20/args.json"))
    torch.hub.set_dir(args[args.index("--perceptual-cache") + 1])
    metric = s.LPIPS(net="squeeze", verbose=False).eval().cuda()
    paths = [Path(args[args.index(flag) + 1]) for flag in ("--image", "--video")]
    images, videos = [], []
    for j, path in enumerate(paths):
        rows = json.load(open(path))["validation"]
        for i, row in enumerate(random.Random(6401).sample(rows, min(len(rows), 16))):
            row["file"] = str(path.parent / row["file"])
            if "references" in row:
                row["references"] = [str(path.parent / r) for r in row["references"]]
            if not j:
                images.append(s.visual_input(row, 192, "cuda"))
            else:
                n = row.get("target_blocks", row["used_frames"] // 4)
                if n < 4:
                    continue
                lo = row.get("start_block", 0) + (n - 4) // 2
                x = s.read_video_window(
                    Path(row["file"]), lo, 4, 192, include_previous=False
                ).cuda()
                w, m = [a.cuda() for a in s.aligned_audio(Path(row["file"]), lo, 4)]
                if m.all():
                    videos.append((x, w, m))
    for arm in "ABCD":
        net = TrialMedia(arm).cuda().eval()
        net.visual.decoder.channels_last_repair = True
        ck = torch.load(
            arm + "/checkpoint.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        assert ck["step"] == 4096
        net.load_state_dict(ck["model"])
        del ck
        scores = {}
        for name, items in [("image", images), ("video", videos)]:
            results = []
            for i, item in enumerate(items):
                with torch.autocast("cuda", torch.bfloat16):
                    if name == "image":
                        x, refs = item
                        gt = s.rgb(x[:, None])
                        c, y = net.reconstruct_image(
                            x,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device="cuda").manual_seed(
                                43 + i
                            ),
                        )
                    else:
                        x, w, mask = item
                        gt = s.rgb(x[1:])
                        c, y, _ = net(x, w, mask, 43 + i, sample=True)
                y = y.float().clamp(0, 1)

                def psnr(y):
                    return float(-10 * (y - gt).square().mean().log10())

                results.append(
                    [
                        psnr(y),
                        float(metric(y, gt, normalize=True).mean()),
                        psnr(c.float().clamp(0, 1)),
                    ]
                )
            scores[name] = results
        # Time complete observed reconstruction including direct codec, current and four-block temporal path.
        scores["ms"] = {}
        for k in (1, 2, 4, 8, 16):
            net.visual.head.steps = k
            times = []
            for it in range(10):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                with torch.autocast("cuda", torch.bfloat16):
                    net(*videos[0], 43, sample=True)
                torch.cuda.synchronize()
                if it >= 3:
                    times.append(1000 * (time.perf_counter() - begin) / 4)
            scores["ms"][k] = statistics.median(times)
        print(arm, len(videos), scores["ms"], flush=True)
        Path(arm + "/holdout.json").write_text(json.dumps(scores, indent=2))
        del net


if __name__ == "__main__":
    run()
