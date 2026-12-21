"""Re-score the final two-step models and test linear in-sample latent readout capacity."""

import argparse
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import NativeHistoryDetail, build
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec, rgba


@torch.inference_mode()
def memory_control(items, hidden, clip, dc):
    # Fit spatial templates on the training clip; test that the frozen conditions can
    # identify these particular blocks. No block index is an input to the fitted readout.
    x = torch.cat(hidden).cpu().double()
    x = torch.cat((x - x.mean(0), torch.ones(len(x), 1, dtype=x.dtype)), 1)
    residual = torch.stack(
        [
            (i[3].float() - i[2][-1][..., -256:].float().repeat(1, 1, 1, 4)).flatten()
            for i in items
        ]
    )
    gram = torch.zeros(len(x), len(x), device=residual.device, dtype=torch.float64)
    for chunk in residual.split(65536, dim=1):
        gram += (chunk @ chunk.T).double()
    _, u = torch.linalg.eigh(gram.cpu())
    result = {"design_rank": int(torch.linalg.matrix_rank(x)), "blocks": len(x)}
    for rank in (8, 32, 72):
        target_coeff = u[:, -rank:]
        weights = torch.linalg.lstsq(x, target_coeff, driver="gelsd").solution
        coeff = (x @ weights).float().cuda()
        templates = target_coeff.T.float().cuda() @ residual
        hand = whole = hn = wn = 0
        for i, item in enumerate(items):
            prev = item[2][-1][..., -256:].float().repeat(1, 1, 1, 4)
            pred = prev + (coeff[i : i + 1] @ templates).reshape_as(prev)
            gt = item[4].float() / 255
            err = (dc.decode(pred) - gt).square().mean(1)
            whole += err.double().sum().item()
            wn += err.numel()
            if i < 17:
                (ys, xs), mask = hand_region(clip, gt)
                hand += err[1:, ys, xs][mask].double().sum().item()
                hn += int(mask.sum())
        result[rank] = dict(
            params=templates.numel() + weights.numel(),
            full=10 * math.log10(wn / whole),
            hand=10 * math.log10(hn / hand),
        )
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "trunk", "decoder", "previous_implementation"):
        p.add_argument(key, type=Path)
    p.add_argument("--history-swap", action="store_true")
    args = p.parse_args()
    root = args.run
    torch.set_num_threads(1)
    clips = torch.load(root / "clip.pt", mmap=True, weights_only=True)
    trunk, prefix = FrozenTrunk.load(args.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    dc = DisplayCodec(args.decoder, "cuda")
    if args.history_swap:
        net, _ = build("dit", "direct_velocity", gate_state=True)
        state = torch.load(
            root / "endpoint/head.pt", mmap=True, map_location="cpu", weights_only=True
        )
        net.load_state_dict(state["model"])
        net.cuda().eval()
        report = {}
        for mode in ("correct", "other_condition", "other_previous_grid", "both"):
            sq = hand = n = count = 0
            for i, item in enumerate(items):
                other = (i + len(items) // 2) % len(items)
                history = list(item[2])
                if mode in ("other_previous_grid", "both"):
                    history[-1] = items[other][2][-1]
                code = hidden[other if mode in ("other_condition", "both") else i]
                with amp():
                    cond = net.prepare(code, history)
                gt = item[4].float() / 255
                rgb = dc.decode(advance(net, cond, draw(item, 7050 + i), 2, 2))
                err = (rgb - gt).square().mean(1)
                sq += err.double().sum().item()
                n += err.numel()
                if i < 17:
                    (ys, xs), mask = hand_region(clips[0], gt)
                    hand += err[1:, ys, xs][mask].double().sum().item()
                    count += int(mask.sum())
            report[mode] = {
                "full": 10 * math.log10(n / sq),
                "hand": 10 * math.log10(count / hand),
            }
        print(report, flush=True)
        (root / "history-swap.json").write_text(json.dumps(report, indent=2))
        return
    result = {"linear_control": memory_control(items, hidden, clips[0], dc)}
    print("memory control", result, flush=True)
    (root / "memory-control.json").write_text(json.dumps(result, indent=2))
    models = {}
    for arm in ("straight", "endpoint", "native"):
        net, _ = build("dit", "direct_velocity", gate_state=True)
        if arm == "native":
            net.native_history_detail = NativeHistoryDetail(dc.codec.basis)
        ck = torch.load(
            root / arm / "head.pt", map_location="cpu", mmap=True, weights_only=True
        )
        assert ck["step"] == 2048
        net.load_state_dict(ck["model"])
        models[arm] = net.cuda().eval()
    spec = importlib.util.spec_from_file_location(
        "old_dit", args.previous_implementation
    )
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old_field, _ = old.build("dit", "direct_velocity", gate_state=True)
    old_field.load_state_dict(models["straight"].state_dict())
    old_field.cuda().eval()
    errors = []
    for i in (0, 9, 71):
        with amp():
            c1 = old_field.prepare(hidden[i], items[i][2])
            c2 = models["straight"].prepare(hidden[i], items[i][2])
        noise = draw(items[i], 7050 + i)
        z1 = advance(old_field, c1, noise, 2, 2)
        z2 = advance(models["straight"], c2, noise, 2, 2)
        errors.append((z1 - z2).abs().max().item())
    result["old_new_batch1_max"] = errors
    del old_field
    pred = {}
    encoder = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "2048x1216",
            "-r",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "overfit-12s.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    errors = {arm: 0.0 for arm in models}
    for i, item in enumerate(items):
        gt = item[4].float() / 255
        pred["Original"] = rgba(gt)
        noise = draw(item, 7050 + i)
        for arm, model in models.items():
            with amp():
                cond = model.prepare(hidden[i], item[2])
            rgb = dc.decode(advance(model, cond, noise, 2, 2))
            pred[arm] = rgba(rgb)
            errors[arm] += (rgb - gt).square().mean(1).double().sum().item()
        for j in range(4):
            panel = np.zeros((1216, 2048, 3), dtype=np.uint8)
            for k, (arm, label) in enumerate(
                [
                    ("Original", "Original"),
                    ("straight", "Baseline DiT"),
                    ("endpoint", "Half-step target"),
                    ("native", "Learned history detail"),
                ]
            ):
                x, y = 1024 * (k % 2), 608 * (k // 2)
                cv2.putText(
                    panel,
                    label,
                    (x + 10, y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                panel[y + 32 : y + 608, x : x + 1024] = pred[arm][j]
            encoder.stdin.write(panel.tobytes())
    encoder.stdin.close()
    assert encoder.wait() == 0
    for arm, sq in errors.items():
        db = 10 * math.log10((72 * 4 * 576 * 1024) / sq)
        expected = json.loads((root / arm / "scores-2048-7050.json").read_text())[
            "model_full"
        ]
        assert abs(expected - db) < 0.003
    (root / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
