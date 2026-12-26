"""Read atomic checkpoints without occupying a training GPU or changing the jobs."""

import argparse
import json
import os
import time
from pathlib import Path
import torch
from audio_dual_history import evaluate
from train_audio_flow import Clips, ContinuousAudioCodec, CausalAudioTokenizer, MultiMel


@torch.inference_mode()
def watch(root, pid):
    torch.set_num_threads(3)
    log = root / "probe.jsonl"
    seen = (
        {json.loads(line)["step"] for line in log.read_text().splitlines()}
        if log.exists()
        else set()
    )
    model = None
    previous = None
    while True:
        path = root / (
            "chart-start.pt"
            if not seen and (root / "chart-start.pt").exists()
            else "latest.pt"
        )
        if (
            not path.exists()
            or (path.stat().st_ino, path.stat().st_mtime_ns) == previous
        ):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(5)
            continue
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            previous = stat.st_ino, stat.st_mtime_ns
            ck = torch.load(f, map_location="cpu", weights_only=True)
        step = ck["step"]
        if step in seen:
            continue
        if model is None:
            cfg = argparse.Namespace(**ck["config"])
            cfg.span = 65
            clips = Clips(cfg)
            for i in range(0, len(clips), 2):
                x, mask = clips[i]
                if mask[:17].all():
                    x = x[None, :64000].clone()
                    break
            else:
                raise RuntimeError("no evaluation clip")
            codec = ContinuousAudioCodec()
            codec.load_state_dict(
                torch.load(cfg.codec, map_location="cpu", weights_only=True)["model"]
            )
            codec.eval()
            z = codec.stats.normalize(codec.encode(x)[0])
            model = CausalAudioTokenizer(
                cfg.sequence,
                cfg.id_embedding,
                True,
                slots=64,
                residual=True,
                large120=getattr(cfg, "large120", False),
                direct_same_layer=getattr(cfg, "direct_same_layer", False),
                flow_qk_norm=getattr(cfg, "flow_qk_norm", False),
                flow_shape=getattr(cfg, "flow_shape", None),
                history_blocks=getattr(cfg, "history_blocks", None),
                isolate_flow=getattr(cfg, "isolate_flow", False),
                residual_scale=getattr(cfg, "residual_scale", "none"),
            ).eval()
            mel = MultiMel()
        model.load_state_dict(ck["model"])
        del ck
        scores = evaluate(model, codec, mel, z, x, (1, 2, 4, 8, 16, 32, 64))
        with log.open("a") as f:
            print(json.dumps(dict(step=step, **scores), allow_nan=False), file=f)
        print(step, len(scores), flush=True)
        seen.add(step)


if __name__ == "__main__":
    import sys

    watch(Path(sys.argv[1]), int(sys.argv[2]))
