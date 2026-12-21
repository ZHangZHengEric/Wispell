import argparse
import json
import torch
import random
import statistics
from pathlib import Path
from spectral_packet import dct, idct, pack, unpack
from train_mixed_reconstruction import read_music_blocks, aligned_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arguments", type=Path, help="JSON list of training arguments")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args = json.loads(args.arguments.read_text())
    for k in ["--music", "--video"]:
        p = Path(args[args.index(k) + 1])
        m = json.load(open(p))
        waves = []
        for part in ["train", "validation"]:
            rows = m[part]
            count = 24 if k == "--video" else 10
            ids = [0] + random.Random(1981).sample(range(1, len(rows)), count - 1)
            for i in ids:
                r = rows[i]
                f = p.parent / r["file"]
                s = r.get("start_block", 0)
                w = (
                    read_music_blocks(f, s, 12)
                    if k == "--music"
                    else aligned_audio(f, s, 12)[0]
                )
                waves.append(w.view(12, -1))
        x = torch.stack(waves)
        z = dct(x)
        print(k, len(x), "error", (idct(z) - x).abs().max().item())
        for width in [1024, 1280, 1536, 2048]:
            for group in [8, 16, 20, 32, 40]:
                y = idct(unpack(pack(z, width, group), group))
                db = (
                    10 * (x.square().sum((1, 2)) / (x - y).square().sum((1, 2))).log10()
                )
                print(
                    width,
                    group,
                    round(statistics.median(db.tolist()), 2),
                    round(db.min().item(), 2),
                    round(db[0].item(), 2),
                )


if __name__ == "__main__":
    main()
