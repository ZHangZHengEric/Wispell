"""Read-only residual tokenizer probes. One GPU shared across all watched runs."""

import argparse
from pathlib import Path
import time
import json
import os
import torch
import torch.nn.functional as F
import soundfile as sf
from train_audio_flow import ContinuousAudioCodec, CausalAudioTokenizer, MultiMel
from audio_dual_charts import RATES

FLOW = ("flow.", "dec_read.", "base_condition.")


def norm(v):
    return v.flatten(1).norm(dim=1).clamp_min(1e-10)


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1)).mean()


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def attention_stats(block, packed):
    """First eight blocks per layer. Measure input scale and effective attention."""
    from wispell_video.audio_tokenizer import normalize_qk
    q, k, _ = packed[:8].float().unflatten(-1, (3, -1, 64)).permute(2, 0, 3, 1, 4)
    qr, kr = q.square().mean().sqrt(), k.square().mean().sqrt()
    if block.qk_norm:
        q, k = normalize_qk(q, k)
    logits = (q @ k.transpose(-2, -1)) / 8
    abs_scores = logits.abs().flatten()
    p99 = abs_scores.kthvalue(max(1, int(abs_scores.numel() * .99))).values
    saturated = (logits.softmax(-1).amax(-1) > .999).float().mean()
    return torch.stack((qr, kr, p99, saturated))


def score(m, codec, mel, x, z, eps, k, ids, prev, extended=False):
    def wave(y):
        return codec.decode(codec.stats.restore(y))[0]

    def run(n):
        return m.decode(ids[..., :k].repeat(2, 1, 1), n, eps.flatten(0, 1)).view_as(eps)

    base = m.decode(ids[..., :k], 0, eps[0])
    residual = z - base
    fsq = m.encoder.fsq.unpack(ids[..., :k])
    row = {"direct/residual_mse": residual.square().mean()}
    if prev:
        old = prev["ids"][..., :k]
        old_q = m.encoder.fsq.unpack(old)
        old_r = prev[k]
        row.update(
            {
                "encoder/id_change_rate": (old != ids[..., :k]).float().mean(),
                "encoder/fsq_change_rate": (old_q != fsq).float().mean(),
                "encoder/fsq_cosine": cosine(old_q, fsq),
                "flow/target_drift": norm((old_r - residual).reshape(1, -1))[0]
                / norm(old_r.reshape(1, -1))[0],
                "flow/target_cosine": cosine(old_r, residual),
                "direct/old_id_mse": (m.decode(old, 0, eps[0]) - z).square().mean(),
            }
        )
    loss = {}
    for n in (0, 1, 4, 16, 32, 8) if extended else (0, 1, 4, 8):
        label = f"flow{n}" if n else "direct"
        pred = run(n) if n else base[None]
        w = torch.stack([wave(y) for y in pred])
        loss[label] = torch.stack([mel(v, x) for v in w]).mean(0)
        row["mel/" + label] = loss[label].mean()
        row["snr/" + label] = torch.stack(
            [20 * torch.log10(norm(x) / norm(v - x)) for v in w]
        ).mean()
    # Swap only the current codes seen by Flow. Replay the same clean arm's
    # per-block decoder history, including its Direct estimate, in the wrong arm.
    q = F.pad(fsq, (0, 0, 0, 64 - k)).repeat(2, 1, 1, 1)
    keep = torch.full_like(ids[..., 0], k).repeat(2, 1)
    mem = m.memory(pred.flatten(0, 1), q, keep)
    seg = torch.zeros_like(keep)
    start = eps.flatten(0, 1)
    # Split only independent songs. Preserve all time positions and the
    # global permutation of wrong codes, even when sharing a training GPU.
    size = int(os.getenv("WISPELL_REPLAY_BATCH", len(start)))
    slices = [slice(i, i + size) for i in range(0, len(start), size)]
    direct = torch.cat([
        m.velocity(torch.zeros_like(start[j]), torch.zeros_like(keep[j], dtype=z.dtype),
                   q[j], keep[j], mem[j], seg[j], direct=True)
        for j in slices
    ])

    def replay(codes, measure=False):
        y = start
        for i in range(8):
            t = z.new_full(keep.shape, i / 8)
            velocity = torch.cat([
                m.velocity(y[j], t[j], codes[j], keep[j], mem[j], seg[j], base=direct[j])
                for j in slices
            ])
            if measure and i == 0:
                row["flow/velocity_rms_t0"] = velocity.square().mean().sqrt()
            y = y + velocity / 8
        return (direct + y).view_as(eps)

    # Observe the first t=0 call only, with no extra model evaluations.
    stats = {}
    def capture(block):
        def hook(module, inputs, output):
            if block not in stats:
                stats[block] = attention_stats(block, output)
        return hook
    hooks = [b.qkv.register_forward_hook(capture(b)) for b in m.flow.blocks[:-1]]
    try:
        correct = replay(q, measure=True)
    finally:
        for handle in hooks:
            handle.remove()
    maxima = torch.stack(list(stats.values())).amax(0)
    for key, value in zip(("raw_q_rms", "raw_k_rms", "logit_abs_p99", "saturation"), maxima):
        row["flow/max_layer_" + key] = value
    wrong = replay(q.roll(1, 0))
    row["flow/replay_rmse"] = (pred - correct).square().mean().sqrt()
    row["flow/condition_gain"] = torch.stack(
        [mel(wave(a), x) - mel(wave(v), x) for a, v in zip(wrong, correct)]
    ).mean()
    correction = pred.flatten(0, 1) - direct
    row["flow/noise_cosine"] = cosine(correction, start)
    row["flow/target_cosine_pred"] = cosine(correction, z.repeat(2, 1, 1, 1) - direct)
    row["flow/seed_sensitivity"] = (norm(w[0] - w[1]) / norm(x)).mean()
    for label in ("direct", "flow1", "flow4"):
        diff = loss[label] - loss["flow8"]
        key = label.removeprefix("flow")
        row["flow/gain_8_vs_" + key] = diff.mean()
        row["flow/win_8_vs_" + key] = (diff > 0).float().mean()
    return {n: float(v) for n, v in row.items()}, residual


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--codec", required=True)
    p.add_argument("--three-songs", action="store_true")
    p.add_argument("--baseline")
    p.add_argument("pairs", nargs="+", help="diagnostics-dir=training-dir")
    args = p.parse_args()
    torch.set_num_threads(2)
    pairs = {Path(i): Path(j) for i, j in (a.split("=") for a in args.pairs)}
    x = torch.stack(
        [
            torch.from_numpy(sf.read(args.refs / f"{i}-ref.wav", dtype="float32")[0])
            for i in (range(1, 4) if args.three_songs else range(8))
        ]
    ).cuda()
    codec = ContinuousAudioCodec().eval()
    codec.load_state_dict(
        torch.load(args.codec, weights_only=True, map_location="cpu")["model"]
    )
    codec.cuda()
    mel = MultiMel().cuda()
    z = codec.stats.normalize(codec.encode(x)[0])
    eps = torch.randn((2, *z.shape), generator=torch.Generator().manual_seed(71)).cuda()
    if any(root.name == "frozen" for root in pairs) and not args.baseline:
        p.error("frozen diagnostics require --baseline")
    fixed = torch.load(args.baseline, weights_only=True, map_location="cpu")["model"] if args.baseline else None
    seen = {}
    while pairs:
        for root, source in list(pairs.items()):
            root.mkdir(parents=True, exist_ok=True)
            prev_file = root / "prior.pt"
            prev = (
                torch.load(prev_file, weights_only=True, map_location="cuda")
                if prev_file.exists()
                else {}
            )
            last = prev.get("step", 0)
            queue = sorted(
                (int(f.stem), f) for f in root.glob("[0-9]*.pt") if int(f.stem) > last
            )
            path = queue[0][1] if queue else source / "latest.pt"
            if not queue:
                pid = Path(str(source) + ".pid")
                if (not path.exists() or seen.get(root) == path.stat().st_ino) and (
                    not pid.exists()
                    or not Path("/proc/" + pid.read_text().strip()).exists()
                ):
                    (root / "finished").touch()
                    del pairs[root]
                    continue
                if not path.exists() or seen.get(root) == path.stat().st_ino:
                    continue
            with path.open("rb") as f:
                seen[root] = os.fstat(f.fileno()).st_ino
                ck = torch.load(f, weights_only=True, map_location="cpu")
            step = ck["step"]
            if step <= last or step % 1000:
                continue
            cfg = ck["config"]
            if root.name == "frozen":
                assert all(
                    torch.equal(v, ck["model"][name])
                    for name, v in fixed.items()
                    if not name.startswith(FLOW)
                )
            m = CausalAudioTokenizer(
                128,
                False,
                True,
                slots=64,
                residual=True,
                large120=cfg.get("large120", False),
                direct_same_layer=cfg.get("direct_same_layer", False),
                flow_qk_norm=cfg.get("flow_qk_norm", False),
                flow_shape=cfg.get("flow_shape", None),
                flow_adaln=cfg.get("flow_adaln", False),
                history_blocks=cfg.get("history_blocks", None),
                isolate_flow=cfg.get("isolate_flow", False),
            ).eval()
            m.load_state_dict(ck["model"])
            del ck
            m.cuda()
            ids = m.encode(z)
            state = {"ids": ids, "step": step}
            hist = prev if step - last == 1000 else None
            charts = {}
            print("start", root.name, step, flush=True)
            for k in RATES:
                result, state[k] = score(
                    m, codec, mel, x, z, eps, k, ids, hist, args.three_songs
                )
                for name, v in result.items():
                    charts.setdefault(name, []).append(v)
            del m
            torch.cuda.empty_cache()
            payload = {
                "step": step,
                "charts": charts,
                "encoder/entropy_bits": float(
                    torch.distributions.Categorical(
                        probs=torch.bincount(ids.flatten()).float()
                    ).entropy()
                    / 0.69314718
                ),
            }
            line = json.dumps(payload, allow_nan=False)
            with (root / "diag.jsonl").open("a") as f:
                print(line, file=f)
            atomic_save(state, prev_file)
            print("done", root.name, step, max(charts["flow/replay_rmse"]), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
