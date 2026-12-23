"""Offline EnCodec 24 kHz mono, 3 kbps bridge for the Qwen audio experiment."""

import argparse
import wave
from pathlib import Path

import numpy as np
import torch
from encodec import EncodecModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=Path,
        help="Official EnCodec 24 kHz state dict. Otherwise use model cache.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--encode", type=Path, nargs="+")
    group.add_argument("--decode", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = EncodecModel.encodec_model_24khz(pretrained=args.weights is None)
    if args.weights:
        model.load_state_dict(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
    model.eval()
    model.set_target_bandwidth(3.0)
    if args.encode:
        import soundfile

        rows = []
        for path in args.encode:
            raw, sr = soundfile.read(path, dtype="float32", always_2d=True)
            y = torch.from_numpy(raw.T)
            if y.shape[0] != 1 or sr != 24000 or y.shape[-1] % 320:
                raise ValueError("Expected mono 24 kHz, a multiple of 320 samples")
            rows.append(y)
        frames = model.encode(torch.stack(rows))
        assert len(frames) == 1 and frames[0][1] is None
        np.save(args.output, frames[0][0].transpose(1, 2).numpy())
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        packet = np.load(args.decode, allow_pickle=False)
        for i, (row, n) in enumerate(zip(packet["a"], packet["end"], strict=True), 1):
            if not (
                0 < n <= len(row)
                and row.shape[1:] == (4,)
                and np.all((0 <= row[:n]) & (row[:n] < 1024))
            ):
                raise ValueError(f"Invalid audio IDs or length in sample {i}")
            ids = torch.from_numpy(row[:n]).long().T[None].contiguous()
            y = model.decode([(ids, None)])[0, 0]
            with wave.open(str(args.output / f"{i}.wav"), "wb") as w:
                w.setparams((1, 2, 24000, 0, "NONE", "NONE"))
                w.writeframes(
                    (y.clip(-1, 1) * 32767).round().numpy().astype("<i2").tobytes()
                )


if __name__ == "__main__":
    main()
