"""Replay both fine-grid ablation heads with matched noise and export the 12-second clip."""

import argparse
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from audit_velocity_trajectory import hand_region
from calibrate_seed_state import advance, draw
from head_factorial_data import FrozenTrunk, live_inputs
from head_factorial_models import RawConditionReadout, build
from run_head_factorial import amp, one_trunk
from score_sharp_packet import DisplayCodec, rgba


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "blocks", "trunk", "decoder"):
        p.add_argument(arg, type=Path)
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--temporal-ablation", action="store_true")
    comparison.add_argument("--rgb-delta-baseline", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    clips = torch.load(a.blocks, weights_only=True, mmap=True, map_location="cpu")
    trunk, prefix = FrozenTrunk.load(a.trunk)
    items = live_inputs(clips, trunk, prefix)
    hidden = [one_trunk(trunk, item) for item in items]
    del trunk
    dc = DisplayCodec(a.decoder, "cuda")
    models = {}
    arms = (
        ("weight1", "weight4") if a.temporal_ablation else ("endpoint", "raw_endpoint")
    )
    folders = {arm: a.run / arm for arm in arms}
    updates = 2048
    if a.rgb_delta_baseline:
        updates = 1024
        folders = {"baseline": a.rgb_delta_baseline, "delta": a.run / "delta"}
    for arm, folder in folders.items():
        net, _ = build("dit", "direct_velocity", gate_state=True)
        ck = torch.load(
            folder / "head.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        assert ck["step"] == updates
        if "raw_condition_readout.readout" in ck["model"]:
            net.raw_condition_readout = RawConditionReadout()
        if a.temporal_ablation:
            assert ck["config"]["temporal_error_weight"] == int(arm[-1])
        if a.rgb_delta_baseline:
            assert ck["config"].get("rgb_delta_weight", 0) == int(arm == "delta")
            assert ck["config"]["region"] == "frame_change"
        net.load_state_dict(ck["model"])
        models[arm] = net.cuda().eval()
    frames_seen = 0
    scores = {}
    crops = {}
    panels = (
        ("original", "Original"),
        ("endpoint", "No direct connection"),
        ("raw_endpoint", "Direct condition"),
        ("raw_wrong", "Direct model / wrong condition"),
    )
    if a.temporal_ablation:
        panels = (
            ("original", "Original"),
            ("codec", "Codec reconstruction"),
            ("weight1", "Temporal error x1"),
            ("weight4", "Temporal error x4"),
        )
    if a.rgb_delta_baseline:
        panels = (
            ("original", "Original"),
            ("codec", "Codec reconstruction"),
            ("baseline", "Moving pixels x29.4"),
            ("delta", "Moving pixels x29.4 + signed RGB differences"),
        )
    with av.open(
        str(a.run / "paired-12s.mp4"), "w", options={"movflags": "+faststart"}
    ) as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 2048, 1216, "yuv420p"
        stream.options = {"crf": "15", "preset": "veryfast", "threads": "6"}
        for idx, item in enumerate(items):
            gt = item[4].float() / 255
            noise = draw(item, 7050 + idx)
            box, mask = hand_region(clips[0], gt)
            ys, xs = box
            images = {"original": rgba(gt), "codec": rgba(dc.decode(item[3].float()))}
            for arm, net in models.items():
                for incorrect in (False, True):
                    used = (idx + 36) % 72 if incorrect else idx
                    with amp():
                        cond = net.prepare(hidden[used], item[2])
                    rgb = dc.decode(advance(net, cond, noise, 2, 2))
                    key = arm.replace("_endpoint", "") + "_wrong" if incorrect else arm
                    err = (rgb - gt).square().mean(1)
                    row = scores.setdefault(key, [0.0, 0, 0.0, 0])
                    row[0] += err.double().sum().item()
                    row[1] += err.numel()
                    if idx < 17:
                        row[2] += err[1:, ys, xs][mask].double().sum().item()
                        row[3] += int(mask.sum())
                    images[key] = rgba(rgb)
            if idx < 17:
                for name, image in images.items():
                    crops.setdefault(name, []).append(image[:, ys, xs].copy())
            for frame in range(4):
                panel = np.zeros((1216, 2048, 3), dtype=np.uint8)
                for k, (name, title) in enumerate(panels):
                    x, y = k % 2 * 1024, k // 2 * 608
                    cv2.putText(
                        panel,
                        title,
                        (x + 12, y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (242, 242, 242),
                        1,
                        cv2.LINE_AA,
                    )
                    panel[y + 32 : y + 608, x : x + 1024] = images[name][frame]
                for packet in stream.encode(
                    av.VideoFrame.from_ndarray(panel, format="rgb24")
                ):
                    container.mux(packet)
                frames_seen += 1
        for packet in stream.encode():
            container.mux(packet)
    assert frames_seen == 288
    rows = {}
    for arm in models:
        expected = json.loads(
            (folders[arm] / f"scores-{updates}-7050.json").read_text()
        )
        for key, ref in (
            (arm, "model"),
            (arm.replace("_endpoint", "") + "_wrong", "shuffled_condition"),
        ):
            sq, n, hand, count = scores[key]
            rows[key] = {
                "full": 10 * math.log10(n / sq),
                "hand": 10 * math.log10(count / hand),
            }
            for field in ("full", "hand"):
                assert abs(rows[key][field] - expected[ref + "_" + field]) < 0.003
    (a.run / "replay.json").write_text(json.dumps(rows, indent=2))
    np.savez_compressed(
        a.run / "hand.npz",
        **{name: np.concatenate(images) for name, images in crops.items()},
    )
    print(rows, flush=True)


if __name__ == "__main__":
    main()
