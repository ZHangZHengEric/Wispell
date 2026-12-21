"""Exchange trained waveform heads while holding sound coordinates fixed.

Each pair uses the same validation windows and two independently trained
checkpoints. The off-diagonal predictions are diagnostics, never candidates
for the joint reconstruction gate.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from audit_wave_paths import batches, describe, schedule, terms
from compare_training_arms import config_key
from consistent_sound import match_slots
from refinement_heads import WaveHead
from still_and_sound import PatchAudioReconstructor


def load_sound(path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = state["model"]
    arm = state["config"]["manifests"][-1][1]
    slots = torch.arange(4096).view(128, 32)[:, 16:].flatten()
    if (
        arm
        not in (
            "frame_cell",
            "frame_rank",
            "frame_rank_motion",
            "frame_rank_local",
            "frame_motion",
            "frame_evidence",
            "frame_tiles",
            "frame_local",
        )
        or not all(
            torch.equal(model[key], slots)
            for key in ("audio_out.idx", "fusion.sound.idx")
        )
        or any(k.startswith("wave_encoder.") for k in model)
    ):
        raise ValueError("expected a direct head with unmodified sound coordinates")

    def build(module, prefix):
        module.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in model.items()
                if k.startswith(prefix)
            }
        )
        return module.eval().cuda()

    return (
        config_key(state),
        state["step"],
        arm,
        build(PatchAudioReconstructor(), "sound."),
        build(WaveHead(), "wave_head."),
    )


def exchange(codecs, heads, wave, valid):
    x = wave.masked_fill(~valid, 0)
    out = {}
    for i, codec in zip("ab", codecs, strict=True):
        code = codec.encode_blocks(x)
        plain = codec.decode_blocks(code).float()
        out["codec_" + i] = plain
        for j, head in zip("ab", heads, strict=True):
            y = head(plain)
            out[i + j] = y
            out["project_" + i + j] = match_slots(y, code, codec.analysis.weight)
    return out


def effects(scores):
    # Average over the two possible orders of replacing the components.
    aa, ab, ba, bb = (scores[k] for k in ("aa", "ab", "ba", "bb"))
    return {
        "joint": bb - aa,
        "codec": ((ba - aa) + (bb - ab)) / 2,
        "head": ((ab - aa) + (bb - ba)) / 2,
        "interaction": (bb - ba) - (ab - aa),
    }


def report(rows):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in rows:
        for mode, data in row["terms"].items():
            groups[row["kind"]][row["id"]][mode].update(data)
    if set(groups) != {"music", "av"}:
        raise ValueError("missing audio domain")
    out = {}
    for kind, sources in groups.items():
        n = len(sources)
        sample = np.random.default_rng(4387).multinomial(n, np.full(n, 1 / n), 2000)
        weights = np.vstack((np.ones((1, n)), sample))
        scores, draws = {}, {}
        for mode in next(iter(sources.values())):
            records = [v[mode] for v in sources.values()]
            total = Counter()
            for r in records:
                total.update(r)
            scores[mode] = describe(total)
            power = weights @ np.array([r["power"] for r in records])
            error = weights @ np.array([r["error"] for r in records])
            draws[mode] = 10 * np.log10(power.clip(1e-24) / error.clip(1e-24))
        contrasts = {}
        for prefix in ("", "project_"):
            values = effects({m: draws[prefix + m] for m in ("aa", "ab", "ba", "bb")})
            for key, v in values.items():
                contrasts[prefix + key] = [v[0], *np.quantile(v[1:], [0.025, 0.975])]
        out[kind] = dict(
            sources=n,
            windows=sum(r["kind"] == kind for r in rows),
            scores=scores,
            effects=contrasts,
        )
    return out


def verify(rows, reference, letter, *, tolerance=0.001):
    """Check coverage per window and SNR per domain against joint inference."""
    observed = {}
    for r in rows:
        key = tuple(r[k] for k in ("kind", "id", "start", "n"))
        if key in observed:
            raise ValueError("duplicate replay window")
        observed[key] = r["terms"]
    totals = defaultdict(Counter)
    with reference.open() as stream:
        for row in map(json.loads, stream):
            if "sound" not in row:
                continue
            key = tuple(row[k] for k in ("label", "source", "start", "n"))
            data = observed.pop(key)
            ref = row["sound"]
            if not math.isclose(data[letter * 2]["power"], ref["power"], rel_tol=2e-6):
                raise ValueError("waveform or valid mask differs")
            totals[key[0]].update(
                error=ref["error"],
                codec=ref["codec"],
                replay=data[letter * 2]["error"],
                direct=data["codec_" + letter]["error"],
            )
    if observed or set(totals) != {"music", "av"}:
        raise ValueError("incomplete joint replay")
    diff = max(
        abs(10 * math.log10(v[x] / v[y]))
        for v in totals.values()
        for x, y in (("error", "replay"), ("codec", "direct"))
    )
    if diff > tolerance:
        raise ValueError(f"joint replay discrepancy {diff} dB")
    return diff


@torch.inference_mode()
def measure(left, right, whole):
    cfg, step, a, codec_a, head_a = load_sound(left)
    other, update, b, codec_b, head_b = load_sound(right)
    if cfg != other or step != update or a == b:
        raise ValueError("expected distinct arms with matching settings and steps")
    scope = "whole" if whole else "matched"
    args = json.loads(Path("train_args.json").read_text())
    spans = (s for s, _ in schedule(args, whole) if s[0] != "image")
    rows = []
    path = Path(f"exchange-{a}-{b}-{step}-{scope}.jsonl")
    with path.open("x") as stream:
        for j, batch in enumerate(batches(spans)):
            labels, w, m = zip(*batch, strict=True)
            w, m = torch.cat(w).cuda(), torch.cat(m).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                outputs = exchange((codec_a, codec_b), (head_a, head_b), w, m)
            for label, data in zip(labels, terms(w, m, outputs), strict=True):
                record = dict(**label, terms=data)
                rows.append(record)
                print(json.dumps(record, allow_nan=False), file=stream)
            if j % 64 == 63:
                stream.flush()
                print("windows", len(rows), flush=True)
    differences = {}
    for letter, arm, ckpt in (("a", a, left), ("b", b, right)):
        ref = ckpt.parent / f"quality-{arm}-{step}-{scope}-2.jsonl"
        differences[arm] = verify(rows, ref, letter)
    return dict(
        left=a,
        right=b,
        step=step,
        scope=scope,
        reference_error_db=differences,
        results=report(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--whole", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    result = measure(opt.left, opt.right, opt.whole)
    print(json.dumps(result, allow_nan=False))
