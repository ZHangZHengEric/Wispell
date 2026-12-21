"""Compare live/averaged wave heads with/without sound coordinate correction."""

import argparse
import json
import math
from pathlib import Path

from compare_full_split import estimate, paired_sources, read


def replay_pair(live_path, ema_path):
    """Read audio-only replays. Each head saw the same code and waveform."""
    arms = {}
    for path, raw, corrected in (
        (live_path, "live", "projection"),
        (ema_path, "ema", "combined"),
    ):
        arms[raw], arms[corrected] = {}, {}
        with path.open() as f:
            for r in map(json.loads, f):
                key = tuple(r[k] for k in ("kind", "id", "start", "n"))
                if key in arms[raw] or key[0] not in ("av", "music"):
                    raise ValueError(f"invalid audio replay window {key}")
                data = r["terms"]
                for name, mode in ((raw, "full"), (corrected, "head_ridge")):
                    if data[mode]["power"] != data["codec"]["power"]:
                        raise ValueError("audio replay reference changed")
                    arms[name][key] = dict(
                        sound=dict(
                            power=data[mode]["power"],
                            error=data[mode]["error"],
                            codec=data["codec"]["error"],
                        )
                    )
    return arms


def compare(arms, *, audio_only=False):
    if set(arms) != {"live", "ema", "projection", "combined"}:
        raise ValueError("expected all four evaluations")
    base = arms["live"]
    totals = {}
    for name, rows in arms.items():
        if rows.keys() != base.keys():
            raise ValueError("mismatched evaluation windows or seeds")
        energies = {}
        for key, row in rows.items():
            source = base[key]
            if source.get("visual") != row.get("visual"):
                raise ValueError(f"visual results changed at {key}")
            if key[0] not in ("music", "av"):
                continue
            sound = row["sound"]
            if any(source["sound"][k] != sound[k] for k in ("power", "codec")):
                raise ValueError(f"reference or codec changed at {key}")
            sums = energies.setdefault(key[0], [0.0, 0.0, 0.0])
            for i, field in enumerate(("power", "error", "codec")):
                sums[i] += sound[field]
        totals[name] = {
            k: dict(snr=10 * math.log10(p / e), codec_snr=10 * math.log10(p / c))
            for k, (p, e, c) in energies.items()
        }
    pairs = {}
    for a, b in (
        ("live", "ema"),
        ("live", "projection"),
        ("live", "combined"),
        ("projection", "combined"),
        ("ema", "combined"),
    ):
        groups = paired_sources(arms[a], arms[b])
        expected = {"av/sound", "music/sound"}
        if not audio_only:
            expected.update({"image/visual", "av/visual", "silent/visual"})
        if set(groups) != expected:
            raise ValueError("missing modality")
        pairs[b + "-" + a] = {
            k: estimate(groups[k + "/sound"]) for k in ("av", "music")
        }
    return dict(
        windows=len(base), blocks=sum(k[3] for k in base), scores=totals, paired=pairs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("step", type=int)
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--audio-replay", action="store_true")
    args = parser.parse_args()
    tag = "whole" if args.whole else "matched"
    suffixes = dict(
        live="",
        ema="_wave_ema",
        projection="_sound_projection",
        combined="_wave_ema_sound_projection",
    )
    if args.audio_replay:
        data = replay_pair(
            *(
                Path(f"sound-{args.arm}{v}-{args.step}-{tag}.jsonl")
                for v in ("", "_wave_ema")
            )
        )
        tag = "audio_" + tag
    else:
        data = {
            k: read(Path(f"quality-{args.arm}{v}-{args.step}-{tag}-2.jsonl"))
            for k, v in suffixes.items()
        }
    result = compare(data, audio_only=args.audio_replay)
    print(
        json.dumps(
            dict(arm=args.arm, step=args.step, scope=tag, **result), allow_nan=False
        )
    )
