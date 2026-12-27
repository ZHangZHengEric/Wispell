"""Standalone training on the same train manifests as the continuous codec."""

import argparse
from contextlib import nullcontext
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import json
import math
from pathlib import Path
import random
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader, Dataset
from wispell_video.audio_tokenizer import AudioFlowTokenizer
from wispell_video.causal_audio import CausalAudioTokenizer, MusicMarkers
from wispell_video.continuous_codecs import ContinuousAudioCodec


def sample_flow_time(shape, device, distribution):
    if distribution == "uniform":
        return torch.rand(shape, device=device)
    if distribution == "logit-normal":
        # Noise -> data, reversing VoxCPM's logit mean of -0.4.
        return torch.sigmoid(torch.randn(shape, device=device) + 0.4)
    raise ValueError(f"unknown time distribution {distribution}")


def residual_groups(model):
    groups = [[], [], []]
    for name, param in model.named_parameters():
        for group, prefixes in zip(groups, (("encoder.", "enc_read."), ("direct.", "direct_read."),
                                            ("flow.", "dec_read.", "base_condition."))):
            if name.startswith(prefixes):
                group.append(param)
                break
        else:
            raise ValueError(f"unassigned residual parameter {name}")
    return groups


class MultiMel(torch.nn.Module):
    """Mean log-magnitude error, 24 kHz. One independent block per row."""
    def __init__(self):
        super().__init__()
        self.scales = (256, 512, 1024)
        for n in self.scales:
            hz = torch.linspace(0, 12000, n // 2 + 1)
            edges = 700 * (torch.logspace(0, math.log10(1 + 12000 / 700), n // 8 + 2) - 1)
            ramp = (hz[:, None] - edges[:-1]) / edges.diff()
            filters = torch.minimum(ramp[:, :-1], 1 - ramp[:, 1:]).clamp_min(0)
            self.register_buffer(f"bank{n}", filters / filters.sum(0).clamp_min(1e-6))
            self.register_buffer(f"win{n}", torch.hann_window(n))

    def forward(self, pred, ref):
        wave = torch.cat([pred, ref], 0).float()
        losses = []
        for n in self.scales:
            fft = torch.stft(wave, n, n // 4, window=getattr(self, f"win{n}"), return_complex=True)
            mel = fft.abs().transpose(1, 2) @ getattr(self, f"bank{n}")
            a, b = (mel + 1e-3).log().chunk(2)
            losses.append((a - b).abs().mean((1, 2)))
        return torch.stack(losses).mean(0)


class Clips(Dataset):
    def __init__(self, a):
        from train_standalone_codec import sources

        a.kind = "audio"
        self.a = a
        self.items = []
        self.counts = Counter()
        for kind, path, pos, length in sources(a, "train"):
            unit = 4000 if kind == "audio" else 1
            self.counts[kind] += length // unit
            for j in range(0, length // unit, a.span - 1):
                left = int(j > 0)
                n = min(a.span - 1, length // unit - j)
                self.items.append(
                    ((kind, path, pos + (j - left) * unit, (n + left) * unit), left)
                )
        random.Random(a.seed).shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from train_standalone_codec import load

        item, left = self.items[index]
        _, x, valid = load(self.a, item)
        mask = valid.reshape(-1, 4000).all(-1)
        mask[:left] = False
        return x.flatten(), mask


@torch.no_grad()
def probe(m, codec, z, x, rates=(1, 2, 4, 8, 16, 32)):
    ids = m.encode(z)
    noise = torch.randn(
        z.shape,
        device=z.device,
        generator=torch.Generator(device=z.device).manual_seed(71),
    )
    out = {}
    for k in ((0,) if getattr(m, "residual", False) else (0, *rates)):
        y = z if not k else m.decode(ids[..., :k], 8, noise)
        wav = codec.decode(codec.stats.restore(y))[0]
        out[f"probe/snr_{k or 'codec'}"] = float(
            10
            * torch.log10(x.square().sum() / (wav - x).square().sum().clamp_min(1e-10))
        )
    if getattr(m, "residual", False):
        for steps, label in [(0, "direct"), (8, "flow8")]:
            for k in rates:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                y = m.decode(ids[..., :k], steps, noise)
                wav = codec.decode(codec.stats.restore(y))[0]
                end.record()
                end.synchronize()
                out[f"speed/{label}_ms_per_block_{k}"] = start.elapsed_time(end) / z.size(1)
                out[f"probe/{label}_snr_{k}"] = float(10 * torch.log10(
                    x.square().sum() / (wav-x).square().sum().clamp_min(1e-10)))
    return out


from period_loss import multiscale_period, period_positions

def f5_losses(mel, pred, target):
    # Per block. Reuse the FFT in the existing Mel objective.
    wave = torch.cat([pred, target], 0).float()
    wave_mse = (pred.float() - target.float()).square().mean(-1)
    logmel, mrstft = [], []
    for n in mel.scales:
        mag = torch.stft(wave, n, n // 4, window=getattr(mel, f"win{n}"), return_complex=True).abs()
        a, b = mag.log1p().chunk(2)
        mrstft.append((a - b).abs().mean((1, 2)))
        bands = mag.transpose(1, 2) @ getattr(mel, f"bank{n}")
        a, b = (bands + 1e-3).log().chunk(2)
        logmel.append((a - b).abs().mean((1, 2)))
    return torch.stack(logmel).mean(0), wave_mse, torch.stack(mrstft).mean(0)


@torch.inference_mode()
def fixed_velocity(model, panels, suffix):
    # Independent probe RNGs. Reuse the same held-out noise and times across checkpoints.
    results={}
    for split,(latents,x,lens) in panels.items():
        gen=torch.Generator(device='cuda').manual_seed(1873728)
        total=torch.zeros(2,device='cuda',dtype=torch.float64)
        count=0
        for i in range(0,len(lens),8):
            z=latents[i:i+8,:24].contiguous()
            seg=torch.zeros(z.shape[:2],device=z.device,dtype=torch.long)
            keep=torch.full_like(seg,128)
            valid=torch.arange(z.shape[1],device=z.device)[None]<torch.tensor(lens[i:i+8],device=z.device)[:,None]
            count+=valid.sum().item()
            with torch.autocast('cuda',torch.bfloat16):
                _,q=model.quantize(z,seg)
                mem=model.memory(z,q,keep)
                zero=torch.zeros_like(seg,dtype=torch.float32)
                base=model.velocity(torch.zeros_like(z),zero,q,keep,mem,seg,direct=True)
                eps=torch.randn(z.shape,device=z.device,generator=gen)
                for j in range(5):
                    t=zero if j==0 else (j-1+torch.rand(seg.shape,device=z.device,generator=gen))/4
                    y=eps.lerp(z,t[...,None,None])
                    vel=model.velocity(y,t,q,keep,mem,seg,base=base)
                    err=(vel-(z-eps)).square().mean((-2,-1))
                    total[int(j>0)]+=(err*valid).sum().double()
        prefix='fixed128/'+split+'_'
        results[prefix+'t0_mse'+suffix]=total[0].item()/count
        results[prefix+'velocity_mse'+suffix]=total[1].item()/(4*count)
        assert all(math.isfinite(v) for v in results.values())
    return results

def g1_lr(step, peak, warmup, budget):
    """Use optimizer updates for both warmup and cosine decay."""
    assert 1 <= step <= budget and 1 < warmup < budget
    if step <= warmup:
        return peak * (step - 1) / (warmup - 1)
    phase = (step - warmup) / (budget - warmup)
    return peak * (0.1 + 0.9 * (1.0 + math.cos(math.pi * phase)) / 2)


def g1_eval(step):
    return step in (1, 6, 24, 60, 120, 240, 600, 1200) or step % 500 == 0


def main():
    p = argparse.ArgumentParser()
    for key in ["codec", "manifests", "audio-set", "out"]:
        p.add_argument("--" + key, required=True)
    for key, val in dict(
        epochs=20, span=65, batch=512, seed=41, workers=8, save=1024
    ).items():
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--dual-history", action="store_true")
    p.add_argument("--residual64", action="store_true")
    p.add_argument("--direct-same-layer", action="store_true")
    p.add_argument("--flow-qk-norm", action="store_true")
    p.add_argument("--flow-peak-lr", type=float, help="Separate Flow schedule and per-module clipping")
    p.add_argument("--flow-shape", nargs=2, type=int, metavar=("WIDTH", "DEPTH"))
    p.add_argument("--large120", action="store_true")
    p.add_argument("--isolate-flow", action="store_true")
    p.add_argument("--history-blocks", type=int, help="Maximum earlier blocks per causal read")
    p.add_argument("--sequence", type=int, default=1)
    p.add_argument("--rates", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32],
                   help="Uniform FSQ prefix lengths. For the old baseline use --rates 4 8 16 32.")
    p.add_argument("--tokenizer")
    p.add_argument("--id-embedding", action="store_true")
    p.add_argument("--decoder-only-mel", action="store_true")
    p.add_argument("--flow-mel-weight", type=float)
    p.add_argument("--mel-weight", type=float, default=0.)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--prefix-mix", action="store_true",
                   help="75%% uniform 1..32 and 25%% full prefix. --rates controls evaluation.")
    p.add_argument("--schedule", choices=["uniform", "zero", "det"], default="uniform")
    p.add_argument("--reset-prob", type=float, default=0.)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--resume-epoch", type=str)
    p.add_argument("--overfit-ref-clock", type=int, default=0,
                   help="Repeat three sweep references using the original blocks-per-epoch LR clock")
    p.add_argument("--fixed-id-objective", choices=("mel", "mse"),
                   help="Fork Direct from --resume-epoch, freeze encoder, keep fixed sequence resets and constant LR")
    p.add_argument("--direct-resume-lr", type=float, help="First resumed LR, retaining the remaining cosine schedule")
    p.add_argument("--direct-lr-scale", type=float, default=1.)
    p.add_argument("--direct-grad-clip", type=float, default=1.)
    p.add_argument("--direct-slots", choices=(64,128), type=int, default=64)
    p.add_argument("--direct-from", help="Start a new Direct-only stage from a joint checkpoint")
    p.add_argument("--flow-only-from", help="Fork a Dual64 checkpoint into a fresh run")
    p.add_argument("--adaptive-det", action="store_true")
    p.add_argument("--det-weight", type=float, default=1.0)
    p.add_argument("--monitor-fsq", action="store_true")
    p.add_argument("--archive-epochs", type=int, default=0)
    p.add_argument("--peak-lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sweep-refs")
    p.add_argument("--monitor-gpu", action="store_true")
    p.add_argument("--residual-scale", choices=["none", "ema", "predict"], default="none")
    p.add_argument("--fresh-flow-from", help="Freeze Direct128 and initialize only the residual Flow")
    p.add_argument("--flow-adaln", action="store_true")
    p.add_argument("--flow-ema", type=float, default=0.)
    p.add_argument("--rollout-two", action="store_true")
    p.add_argument("--continuous-flow", action="store_true",
                   help="Full-latent velocity loss with auxiliary Mel")
    p.add_argument("--flow-time-sampling", choices=("uniform", "logit-normal"),
                   help="Continuous Flow time distribution (F3 logit-normal, F4 uniform)")
    p.add_argument("--direct-tokens", action="store_true",
                   help="F2/F3/F4: 32 Direct tokens followed by 32 full-latent states")
    p.add_argument("--full-latent-flow", action="store_true",
                   help="Condition on frozen Direct and integrate noise to the full latent")
    p.add_argument("--flow-grad-clip", type=float, default=1.)
    p.add_argument("--f6b-reference", required=True)
    p.add_argument("--wave-mse-weight", required=True, type=float)
    p.add_argument("--mrstft-weight", required=True, type=float)
    p.add_argument('--period-weight',required=True,type=float)
    a = p.parse_args()
    assert 0 < a.period_weight <= .1
    assert a.continuous_flow and a.direct_tokens and a.accum==1 and a.mel_weight==0.05
    assert a.wave_mse_weight>0 and a.mrstft_weight>0
    if (a.flow_adaln or a.flow_ema) and (not a.fresh_flow_from or not 0 <= a.flow_ema < 1):
        p.error("AdaLN/EMA require stage two and EMA decay in [0,1)")
    stage2 = bool(a.fresh_flow_from)
    if a.flow_time_sampling and not a.continuous_flow:
        p.error("--flow-time-sampling requires --continuous-flow")
    if a.continuous_flow and a.flow_time_sampling is None:
        a.flow_time_sampling = "logit-normal"  # F3 and legacy checkpoints
    if a.direct_tokens and not (a.full_latent_flow and a.flow_ema):
        p.error("--direct-tokens requires --full-latent-flow and Flow EMA")
    if a.continuous_flow and not (stage2 and a.direct_tokens and not a.rollout_two
                                  and a.schedule == "det" and not a.decoder_only_mel):
        p.error("--continuous-flow requires Direct tokens in stage two without --rollout-two")
    if a.full_latent_flow and not (a.rollout_two or a.continuous_flow):
        p.error("--full-latent-flow requires --rollout-two or --continuous-flow")
    if a.rollout_two and not (stage2 and a.schedule == "det" and not a.decoder_only_mel):
        p.error("two-step training requires stage two with the det schedule")
    if not 0 < a.flow_grad_clip < math.inf or (not stage2 and a.flow_grad_clip != 1):
        p.error("Flow clip must be finite and positive in stage two")
    if (a.large120 or a.isolate_flow or a.direct_same_layer or a.flow_shape) and not a.residual64:
        p.error("large120 and flow isolation require residual64")
    scaled = a.residual_scale != "none"
    if scaled and (not a.residual64 or a.dual_history or not a.mel_weight):
        p.error("scale comparison requires residual64, Mel and single-history training")
    if min(a.accum,a.warmup,a.log_every)<1 or a.peak_lr<=0:
        p.error("invalid optimizer schedule")
    if not 0 <= a.reset_prob <= 1 or (a.reset_prob and a.sequence == 1):
        p.error("reset probability requires a causal sequence and must be in [0, 1]")
    if a.overfit_ref_clock and not (a.flow_only_from and a.sweep_refs and a.reset_prob and a.overfit_ref_clock > 0):
        p.error("overfit references require Flow-only, sweep files and history resets")
    if a.flow_only_from and (not a.dual_history or a.resume_epoch):
        p.error("Flow-only requires dual history and a separate output directory")
    if a.dual_history:
        if not (a.residual64 and a.monitor_fsq and a.mel_weight and a.sequence % 4 == 0 and a.det_weight == 1):
            p.error("dual history needs residual64, monitor-fsq, mel, length multiple of four and unit branch weights")
        from audio_dual_history import dual_loss, summarize, by_prefix, evaluate
    observed = a.residual64 and not a.dual_history and bool(a.mel_weight)
    if a.decoder_only_mel and not (observed and a.isolate_flow and not scaled and a.schedule == "det"):
        p.error("--decoder-only-mel requires isolated residual64 with Mel and det schedule")
    if a.flow_mel_weight is not None and not (observed and a.schedule == "det" and math.isfinite(a.flow_mel_weight) and a.flow_mel_weight >= 0):
        p.error("separate Flow Mel weight requires residual64 det with Mel and a nonnegative finite weight")
    split_flow = a.flow_peak_lr is not None
    if a.flow_qk_norm and not a.residual64:
        p.error("Flow QK normalization requires residual64")
    if split_flow and not (observed and a.isolate_flow and a.monitor_fsq and not scaled
                           and math.isfinite(a.flow_peak_lr) and a.flow_peak_lr > 0):
        p.error("Flow LR requires monitored isolated residual64 with Mel and no residual scaling")
    direct_stage = bool(a.direct_from)
    if not math.isfinite(a.direct_grad_clip) or a.direct_grad_clip <= 0 or (
        a.direct_grad_clip != 1. and not direct_stage
    ):
        p.error("--direct-grad-clip needs a positive finite threshold in Direct training")
    wide = a.direct_slots == 128
    if stage2:
        if not (wide and observed and a.isolate_flow and a.large120 and a.monitor_fsq
                and a.flow_qk_norm and a.det_weight == 1 and a.reset_prob
                and not any((direct_stage, split_flow, a.flow_only_from, a.sweep_refs,
                             a.direct_same_layer, scaled, a.fixed_id_objective))):
            p.error("fresh Flow requires frozen Direct128, residual with QK norm, and one LR")
        from audio_flow_stage import init_flow_stage, shared_cache, assess
        from audio_direct_stage import panels
    if wide and not stage2 and (not direct_stage or a.fixed_id_objective):
        p.error("128 slots require joint Encoder + Direct training")
    split_direct = a.direct_lr_scale != 1.
    if split_direct and not (wide and direct_stage and 0 < a.direct_lr_scale < 1):
        p.error("Direct LR scaling requires the wide Direct stage and a factor in (0,1)")
    fixed = a.fixed_id_objective
    if fixed and not (direct_stage and a.direct_resume_lr and a.max_steps and a.reset_prob):
        p.error("fixed IDs require a Direct checkpoint, LR, stop step and history resets")
    if a.direct_resume_lr is not None and not (direct_stage and a.resume_epoch and
            math.isfinite(a.direct_resume_lr) and a.direct_resume_lr > 0):
        p.error("--direct-resume-lr needs a positive finite LR and a Direct epoch resume")
    if direct_stage:
        if not (observed and a.large120 and a.monitor_fsq and a.history_blocks and not any((
            a.direct_same_layer, a.flow_qk_norm, split_flow, a.decoder_only_mel, a.flow_mel_weight,
            a.flow_only_from, a.sweep_refs, scaled, a.flow_shape)) and a.rates == [1,2,4,8,16,32,64] + ([128] if wide else [])):
            p.error("Direct stage requires plain large120 residual64 with Mel, FSQ monitoring and all power-of-two rates")
        from audio_direct_stage import DirectStage, restore_stage, panels, evaluate_direct
    if observed:
        from audio_dual_history import accumulate_observed, by_prefix
    slots = a.direct_slots if a.residual64 else 32
    if a.residual64 and (a.sequence <= 1 or a.schedule != "det" or a.adaptive_det
                         or a.id_embedding or not a.prefix_mix):
        p.error("residual64 requires causal fixed det, prefix mix and no embedding")
    if sorted(set(a.rates)) != a.rates or not 1 <= a.rates[0] <= a.rates[-1] <= slots:
        p.error("--rates must be strictly increasing integers within the prefix budget")
    if a.sequence == 1 and a.schedule != "uniform":
        p.error("mixed schedules require causal training")
    length = a.sequence
    if a.history_blocks is not None and not 1 <= a.history_blocks < length:
        p.error("history window must be positive and shorter than --sequence")
    if not math.isfinite(a.det_weight) or a.det_weight <= 0:
        p.error("--det-weight must be positive and finite")
    if a.det_weight != 1 and (a.schedule != "det" or a.adaptive_det):
        p.error("fixed Det weight requires --schedule det without --adaptive-det")
    if a.monitor_fsq and length == 1:
        p.error("FSQ monitoring requires causal training")
    if a.adaptive_det and (a.schedule != "det" or a.accum != 1):
        p.error("adaptive Det needs --schedule det --accum 1")
    assert 1 <= length <= a.batch and a.batch % length == 0
    causal = length > 1
    markers = MusicMarkers(a.tokenizer) if causal else None
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    assert world == int(os.environ["LOCAL_WORLD_SIZE"])
    if stage2:
        a.flow_world_size = world
    root = Path(a.out)
    # Only continue inside an existing run at its latest complete epoch.
    if not rank and a.resume_epoch and root.exists():
        archive = Path(a.resume_epoch)
        if archive.parent.resolve() != root.resolve() or not archive.samefile(root / "latest.pt"):
            raise ValueError("in-place resume requires the latest epoch checkpoint")
    elif not rank:
        root.mkdir(parents=True, exist_ok=False)
    demo = None
    paired_cache = scaled and world == 1 and a.accum == 2
    stream_cache = None
    if a.overfit_ref_clock:
        import soundfile as sf
        refs = [sf.read(Path(a.sweep_refs)/f"{i}-ref.wav", dtype="float32") for i in (1,2,3)]
        if not all(sr == 24000 and wave.shape == (192000,) for wave, sr in refs):
            raise ValueError("expected three 8-second mono 24kHz files")
        demo_x = torch.stack([torch.from_numpy(wave) for wave,_ in refs]).cuda()
        count = demo_x.numel() // 4000
    else:
        if causal and not rank and not direct_stage:
            # Exactly reproduce baseline rank 0's first intact probe.
            import copy

            old = copy.copy(a)
            old.span = 65
            first = Clips(old)
            for i in range(0, len(first), world):
                x, mask = first[i]
                if mask[:17].all():
                    demo_x = x[None, :64000].clone()
                    break
        clips = Clips(a)
        count = sum(clips.counts.values())
        # Reproduce the order in the original 2-rank cache (16 batches per rank).
        if paired_cache:
            span = 32 * max(1, 1040 // a.span)
            clips.items = [item for start in range(0,len(clips.items),span)
                           for parity in (0,1) for item in clips.items[start+parity:start+span:2]]
        stream_latents = (wide and (a.resume_epoch or a.direct_tokens) and not fixed and set(clips.counts) == {"audio"})
        if not stream_latents:
            clips.items = clips.items[rank::world]
            loader = DataLoader(
                clips,
                batch_size=max(1, 1040 // a.span),
                num_workers=a.workers,
                pin_memory=True,
                prefetch_factor=2,
            )
            it = iter(loader)
    codec = ContinuousAudioCodec()
    codec.load_state_dict(
        torch.load(a.codec, map_location="cpu", weights_only=True)["model"]
    )
    codec.requires_grad_(False).eval().cuda()
    if not direct_stage and causal and (not rank or a.overfit_ref_clock):
        demo_x = demo_x.cuda()
        demo = (codec.stats.normalize(codec.encode(demo_x)[0]), demo_x)
    m = (DirectStage(length, a.history_blocks, slots) if direct_stage else
         CausalAudioTokenizer(length, a.id_embedding, a.schedule == "det", slots=slots, residual=a.residual64, residual_scale=a.residual_scale,
                              large120=a.large120, isolate_flow=a.isolate_flow,
                              direct_same_layer=a.direct_same_layer, flow_shape=a.flow_shape, history_blocks=a.history_blocks,
                              flow_qk_norm=a.flow_qk_norm, flow_adaln=a.flow_adaln,
                              full_latent_flow=a.full_latent_flow, direct_tokens=a.direct_tokens)
         if causal else AudioFlowTokenizer(a.id_embedding)).cuda()
    if causal:
        a.history_blocks = m.history_blocks
    mel = MultiMel().cuda() if a.mel_weight else None
    if not rank:
        import hashlib
        h = hashlib.sha256()
        for name, param in m.named_parameters():
            if "deterministic_marker" not in name and not name.startswith("scale_head."):
                h.update(param.detach().cpu().numpy().tobytes())
        print("shared init", h.hexdigest())
    if stage2:
        # Load the frozen Direct parent first for strict compatibility checks.
        init_flow_stage(m, a)
        fork=torch.load(a.f6b_reference, map_location='cpu', weights_only=True, mmap=True)
        assert fork['step']==73500 and fork['config']['period_weight']==a.period_weight
        assert count==10800 and world==4
        steps_per_epoch = math.ceil(count / (a.batch * world * a.accum))
        assert steps_per_epoch == 6 and a.max_steps == 50000
        assert a.epochs == math.ceil(a.max_steps / steps_per_epoch)
        assert a.warmup == round(.02 * a.max_steps) and a.peak_lr == 5e-5
        assert a.prefix_mix and a.direct_slots == 128 and a.flow_time_sampling == 'uniform'
        assert (a.mel_weight,a.wave_mse_weight,a.mrstft_weight,a.period_weight)==(.05,40.,1.,.04)
        a.lr_schedule = "linear_warmup_cosine_by_step"
        a.eval_interval = 500
        a.archive_steps = 5000
        if not rank:
            print("G1 optimizer steps",a.max_steps,"warmup",a.warmup,"updates/epoch",steps_per_epoch,
                  "epoch cap",a.epochs,"lr at 1/warmup/end",[g1_lr(i,a.peak_lr,a.warmup,a.max_steps)
                  for i in (1,a.warmup,a.max_steps)],"unchanged five losses and mixed prefixes",flush=True)
        origin=json.loads((Path(a.audio_set)/'report.json').read_text())['parent']
        assert Path(fork['config']['audio_set']).resolve()==Path(origin).resolve()
        assert Path(fork['config']['manifests']).samefile(a.manifests)
        for key in ('continuous_flow','direct_tokens','full_latent_flow','flow_time_sampling','direct_slots','codec','parent_step','mel_weight','history_blocks','sequence','flow_ema','batch','accum','rates','seed','wave_mse_weight','mrstft_weight','peak_lr','reset_prob','flow_grad_clip'):
            assert vars(a)[key]==fork['config'][key], key
        for name, param in m.named_parameters():
            if not param.requires_grad:
                assert torch.equal(param.detach().cpu(),fork['model'][name]),name
        # F6-B is read only for frozen-component and hyperparameter checks.
        assert not a.flow_only_from and not a.flow_adaln and list(a.flow_shape)==[512,15]
        assert not hasattr(m.flow, "freq") and not hasattr(m.flow, "time")
        assert len(m.flow.blocks)==16 and all(type(b).__name__=="Block" for b in m.flow.blocks[:-1])
        assert isinstance(m.flow.blocks[-1],torch.nn.LayerNorm)
        assert not any(hasattr(b,"mod") for b in m.flow.blocks)
        assert not torch.equal(m.flow.noisy.weight.detach().cpu(),fork["model"]["flow.noisy.weight"])
        a.f6b_step=None
        a.reference_f6b_step=fork["step"]
        a.flow_time_conditioning=False
        a.flow_init="random"
        a.variant="G1"
        if not rank:
            with torch.no_grad():
                gen=torch.Generator(device="cuda").manual_seed(123)
                x0=torch.randn(1,4,32,128,device="cuda",generator=gen)
                base0=torch.randn(x0.shape,device="cuda",generator=gen)
                k0=torch.full((1,4),128,dtype=torch.long,device="cuda")
                mem0=torch.randn(1,4,32,m.memory_dim,device="cuda",generator=gen)
                def check_velocity(time_value):
                    return m.velocity(x0,torch.full_like(k0,time_value,dtype=torch.float32),
                                      None,k0,mem0,torch.zeros_like(k0),base=base0)
                v0=check_velocity(0.)
                v1=check_velocity(.875)
                assert torch.isfinite(v0).all() and torch.equal(v0,v1)
                print("G1 15 plain blocks, no time or adaLN, matched frozen F6-B, random Flow seed",a.seed,
                      "same state t=0 vs t=.875 max delta",(v0-v1).abs().max().item(),flush=True)
                start_weight=m.flow.velocity.weight.detach().clone()
                del x0,base0,k0,mem0,v0,v1,check_velocity
        if not rank:
            print("Flow target", "full latent" if a.full_latent_flow else "residual")
            if a.direct_tokens:
                print("32 Direct + 32 state tokens, causal history blocks", m.history_blocks)
                print("objective", "velocity MSE, " + a.flow_time_sampling if a.continuous_flow else "two-step endpoint")
        m.flow_checkpoint_layers = 0 if a.flow_adaln else 6
    if a.flow_only_from:
        for name, param in m.named_parameters():
            param.requires_grad_(name.startswith(("flow.", "dec_read.", "base_condition.")))
    if fixed:
        m.encoder.requires_grad_(False).eval()
        m.enc_read.requires_grad_(False).eval()
    ddp = DistributedDataParallel(m, device_ids=[rank])
    torch.manual_seed(a.seed + rank)
    if stage2 or split_flow or a.dual_history:
        groups = residual_groups(m)
    params = ([{"params": groups[0] + groups[1]}, {"params": groups[2]}]
              if split_flow else m.parameters())
    if stage2:
        params = groups[2]
    if split_direct:
        encoder_names = ("encoder.", "enc_read.")
        enc_indices = [i for i,(k,v) in enumerate(m.named_parameters()) if k.startswith(encoder_names)]
        dec_indices = [i for i,(k,v) in enumerate(m.named_parameters()) if not k.startswith(encoder_names)]
        ordered = list(m.parameters())
        params = [{"params":[ordered[i] for i in indices]} for indices in (enc_indices,dec_indices)]
    opt = torch.optim.AdamW(
        params, lr=3e-4, betas=(0.9, 0.99 if a.residual64 else 0.95), weight_decay=0.01, fused=True
    )
    if direct_stage and not a.resume_epoch:
        if wide:
            from audio_direct_stage import widen_direct
            a.parent_step, a.parent_epoch = widen_direct(m, a.direct_from)
        else:
            a.parent_step, a.parent_epoch, a.peak_lr = restore_stage(m, opt, a.direct_from)
        if not rank:
            print("Direct-only fork",a.parent_step,a.parent_epoch,a.peak_lr)
    if a.overfit_ref_clock:
        warm = demo[0].reshape(count,4096)
        cold = codec.stats.normalize(codec.encode(demo_x.reshape(count,4000))[0]).reshape(count,4096)
        starts = (torch.arange(count, device="cuda") % 48 == 0)[:,None]
        cache = torch.cat([warm, starts, demo_x.reshape(count,4000), cold], dim=1).half()
        assert torch.isfinite(cache).all()
    elif stage2:
        bounded = os.environ.get("WISPELL_BOUNDED_CACHE") == "1"
        if bounded and not (stream_latents and a.span <= 65 and length == 128
                            and a.batch * world * a.accum == 2048):
            raise ValueError("bounded cache requires streaming 128-block sequences and 2048 blocks/update")
        cache = shared_cache(count, bounded=bounded)
        if bounded and not rank:
            print("Bounded streaming cache: release pages every 256 updates")
        if not rank:
            print("cache", count, "blocks", clips.counts, "stage2", vars(a))
    else:
        path = Path("/dev/shm") / f"wispell-{os.getuid()}-{os.environ['MASTER_PORT']}.half"
        if not rank:
            path.touch(exist_ok=False, mode=0o600)
        dist.barrier()
        cache = torch.from_file(
            str(path), shared=True, size=count * (4096 + int(causal) + (4000 if mel else 0)
                                                 + (4096 if a.reset_prob and not wide else 0)), dtype=torch.float16
        ).reshape(count, -1)
        dist.barrier()
        if not rank:
            path.unlink()
            print(vars(a), clips.counts, "params", sum(p.numel() for p in m.parameters()))
    step = n = start_epoch = 0
    det_weight = 4.0 if a.adaptive_det else a.det_weight
    ema = None
    resume_fraction = 0.
    flow_anchor = None
    shadow = None
    if a.flow_ema and not rank:
        live = {k:v.detach() for k,v in m.named_parameters() if v.requires_grad}
        assert not opt.state
        shadow = {k:v.clone() for k,v in live.items()}
        print('G1 EMA from live parameters',len(shadow),'fresh AdamW state entries',len(opt.state),flush=True)
    del fork
    if a.resume_epoch or a.flow_only_from:
        ck = torch.load(a.resume_epoch or a.flow_only_from, map_location="cpu", weights_only=True)
        if ck["config"].get("flow_qk_norm", False) != a.flow_qk_norm:
            raise ValueError("QK normalization differs from checkpoint, do not silently change Flow")
        if (ck["config"].get("flow_peak_lr") is not None) != split_flow:
            raise ValueError("Flow optimizer grouping differs from checkpoint")
        if direct_stage:
            a.parent_step, a.parent_epoch, a.peak_lr = (ck["config"][key] for key in ("parent_step", "parent_epoch", "peak_lr"))
        start_epoch = int(ck["epoch"])
        if a.flow_only_from:
            for key in ("dual_history", "batch", "accum", "seed", "sequence", "span", "reset_prob",
                        "mel_weight", "epochs", "warmup", "peak_lr", "codec", "manifests", "audio_set"):
                if ck["config"][key] != vars(a)[key]:
                    raise ValueError(f"mismatched {key}")
            resume_fraction = ck["epoch"] - start_epoch
            if not 0 < start_epoch < a.epochs or a.max_steps <= ck["step"] or world != 2:
                raise ValueError("expected a two-rank fork and a later absolute stop step")
        elif fixed:
            resume_fraction = ck["epoch"] - start_epoch
            if world != 2 or not 0 < start_epoch < a.epochs:
                raise ValueError("fixed ID fork expects two ranks and a cached Direct checkpoint")
        elif wide:
            resume_fraction = ck["epoch"] - start_epoch
            expected_world = ck["config"].get("flow_world_size", 2) if stage2 else 4
            if not 0 < ck["epoch"] < a.epochs or world != expected_world:
                raise ValueError(f"expected an unfinished checkpoint for {expected_world} ranks")
        elif not 0 < start_epoch == ck["epoch"] < a.epochs:
            raise ValueError("resume requires a completed epoch")
        step = ck["step"]
        if stage2:
            old = ck["config"]
            assert step < a.max_steps
            for key in ("max_steps","lr_schedule","flow_init","flow_time_conditioning","flow_adaln","peak_lr"):
                assert old[key]==vars(a)[key],key
            for key in ("wave_mse_weight","mrstft_weight","f6b_step","period_weight"):
                assert old[key]==vars(a)[key],key
            if old.get("continuous_flow", False) != a.continuous_flow:
                raise ValueError("cannot switch Flow objectives on resume")
            if a.continuous_flow and old.get("flow_time_sampling", "logit-normal") != a.flow_time_sampling:
                raise ValueError("cannot switch time distribution on resume")
            if old.get("direct_tokens", False) != a.direct_tokens:
                raise ValueError("incompatible Direct-token layout on resume")
            # A velocity checkpoint can seed a two-step experiment.
            if old.get("rollout_two") and old.get("full_latent_flow", False) != a.full_latent_flow:
                raise ValueError("Cannot resume a two-step run with a different Flow target")
            for key in ("batch", "accum", "sequence", "span", "seed", "reset_prob",
                        "codec", "manifests", "audio_set", "history_blocks", "mel_weight",
                        "epochs", "warmup", "direct_slots", "flow_shape", "parent_step"):
                if vars(a)[key] != old[key]:
                    raise ValueError(f"Flow resume mismatch: {key}")
            if step < a.warmup:
                # Keep the last applied LR, then ramp to the revised peak.
                flow_anchor = (step, ck["optimizer"]["param_groups"][0]["lr"])
                print("Flow warmup anchor", flow_anchor, "peak", a.peak_lr, "at", a.warmup)
        if direct_stage:
            for key in ("batch","accum","sequence","span","seed","reset_prob","codec","manifests",
                        "audio_set","history_blocks","det_weight","mel_weight","epochs","warmup"):
                if vars(a)[key] != ck["config"][key]:
                    raise ValueError(f"Direct resume mismatch: {key}")
            if ck["config"].get("direct_slots",64) != slots:
                raise ValueError("incompatible Direct slot count")
            if a.max_steps and a.max_steps <= step:
                raise ValueError("stop step must be after the checkpoint")
            if a.direct_resume_lr is not None:
                # At an epoch boundary anchor the first update to the requested rate.
                if step < a.warmup:
                    raise ValueError("cannot re-anchor during warmup")
                a.peak_lr = a.direct_resume_lr / (0.1 + 0.9 * (1 + math.cos(math.pi * start_epoch / a.epochs)) / 2)
                if not rank:
                    print("Direct resume", step, "lr", ck["optimizer"]["param_groups"][0]["lr"],
                          "->", a.direct_resume_lr, "stop", a.max_steps, flush=True)
        if (root/"metrics.jsonl").exists():
            with (root/"metrics.jsonl").open() as rows:
                if any(json.loads(line)["step"] > step for line in rows):
                    raise ValueError("existing metrics extend beyond resume checkpoint")
        state = ck["model"]
        optim = ck["optimizer"]
        if ck["config"]["id_embedding"] and not a.id_embedding:
            # The old optimizer was built from m.parameters() in module order.
            names = [name for name in state if name in dict(m.named_parameters()) or name == "flow.id_embedding.weight"]
            group = optim["param_groups"][0]["params"]
            assert len(names) == len(group)
            removed = group.pop(names.index("flow.id_embedding.weight"))
            optim["state"].pop(removed)
            del state["flow.id_embedding.weight"]
        m.load_state_dict(state, strict=True)
        if split_direct and len(optim["param_groups"]) == 1:
            group, = optim["param_groups"]
            optim["param_groups"] = [dict(group, params=[group["params"][i] for i in indices])
                                     for indices in (enc_indices,dec_indices)]
        if shadow is not None:
            for name, tensor in shadow.items():
                tensor.copy_(ck["flow_ema"][name])
        opt.load_state_dict(optim)
        for p in m.parameters():
            if not p.requires_grad:
                continue
            assert opt.state[p]["exp_avg"].shape == p.shape
        if a.adaptive_det and ck.get("det_ema") is not None:
            ema = ck["det_ema"].cuda()
            det_weight = ck["det_weight"]
        print("resuming", start_epoch, step, "adam states", len(opt.state))
        del ck, state, optim
        torch.manual_seed(a.seed + rank + (0 if wide and not start_epoch else step))
    enc = [p for name,p in m.named_parameters() if name.startswith(("encoder.", "enc_read."))]
    if a.monitor_fsq:
        decoder = [p for name,p in m.named_parameters() if not name.startswith(("encoder.", "enc_read."))]
        fsq_inputs = []
        def capture_fsq(module, args):
            fsq_inputs.append(args[0].detach())
        def grad_norm(params):
            return torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()
        clip_count = torch.zeros((), device="cuda")
        clip_steps = 0
    def encoder_norm(loss):
        grads = torch.autograd.grad(loss, enc, retain_graph=True)
        flat = torch.cat([v.flatten() for v in grads])
        dist.all_reduce(flat)
        return flat.norm() / world
    batch = a.batch * world
    resets = torch.Generator(device="cuda").manual_seed(7301 + rank)

    def shuffled(start, stop, epoch):
        g = torch.Generator().manual_seed(a.seed + epoch * 10**7 + start)
        if causal:
            groups, tail = divmod(stop - start, length)
            order = torch.randperm(groups, generator=g) * length + start
            if tail:
                order = torch.cat([order, torch.tensor([stop - tail])])
            if paired_cache:
                # The two microbatches correspond to old ranks 0 and 1.
                order = torch.cat([part.view(-1, 2).T.reshape(-1) if len(part) % 2 == 0
                                   else torch.cat((part[::2],part[1::2]))
                                   for part in order.split(capacity // length)])
            if epoch == start_epoch and resume_fraction:
                # The first epoch is shuffled chunk by chunk while the cache is filled.
                if stop <= skip:
                    return
                if start < skip:
                    order = order[(skip - start) // length:]
                    start = skip
            if stream_cache is not None:
                pages = stream_cache.ready(order, length, 2 * capacity // length, codec, a.workers)
                groups_iter = (group for page in pages for group in page.split(batch // length))
            else:
                groups_iter = order.split(batch // length)
            for group in groups_iter:
                rows = group[:, None] + torch.arange(length)
                real = min(stop - start, batch)
                start += real
                take = rows[rank::world]
                if not len(take):
                    take = torch.full_like(rows[:1], stop)
                valid = take < stop
                indices = take.clamp_max(stop - 1)
                if a.overfit_ref_clock:
                    indices = indices.remainder(count).cuda()
                data = cache[indices].cuda().float()
                starts = data[..., 4096].bool()
                latent = data[..., :4096]
                if a.reset_prob:
                    starts[:, 0] = True
                    if fixed:
                        starts |= reset_mask[indices].cuda()
                    else:
                        starts |= torch.rand(starts.shape, device="cuda", generator=resets) < a.reset_prob
                    if wide:
                        # The full warm+cold cache would exceed /dev/shm at 1000 h.
                        cold = codec.encode(data[...,4097:8097][starts])[0]
                        latent[starts] = codec.stats.normalize(cold).flatten(1).half().float()
                    else:
                        latent = torch.where(starts.unsqueeze(-1), data[..., -4096:], latent)
                segment = markers.segments(markers.pack(starts))
                yield (
                    latent.reshape(*take.shape, 32, 128),
                    real,
                    valid.cuda(),
                    segment,
                    data[..., 4097:8097] if mel else None,
                )
            return
        order = torch.randperm(stop - start, generator=g) + start
        for idx in order.split(batch):
            if not len(idx):
                continue
            # Give all ranks a backward pass even for a partial final minibatch.
            take = idx[rank::world]
            z = cache[take if len(take) else idx[:1]].cuda().float()
            yield z[:, :4096].reshape(-1, 32, 128), len(idx), len(take), None, z[:, 4096:] if mel else None

    cache_complete = False
    def batches(epoch):
        nonlocal n, demo, cache_complete
        if epoch or stream_cache is not None:
            yield from shuffled(0, n, epoch)
            return
        start = 0
        rounds = torch.tensor(len(loader), device="cuda")
        dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
        rounds = rounds.item()
        chunk = 32 if paired_cache else 16
        for offset in range(0, rounds, chunk):
            parts = []
            for _ in range(min(chunk, len(loader) - offset)):
                x, mask = next(it)
                x = x.cuda(non_blocking=True)
                z = codec.stats.normalize(codec.encode(x)[0])
                if demo is None and mask[:, :17].all(1).any():
                    row = int(mask[:, :17].all(1).int().argmax())
                    demo = (
                        z[row : row + 1, :16].clone(),
                        x[row : row + 1, :64000].clone(),
                    )
                data = z.flatten(2)
                if causal:
                    starts = ~torch.nn.functional.pad(mask[:, :-1], (1, 0), value=False)
                    data = torch.cat([data, starts.cuda().float().unsqueeze(-1)], -1)
                if mel:
                    data = torch.cat([data, x.reshape(len(x), -1, 4000)], -1)
                if a.reset_prob and not wide:
                    # Codec convolutional history spans <4000 samples and attention
                    # is block-local. Only the first block needs a cold encoding.
                    cold = codec.stats.normalize(codec.encode(x.reshape(-1, 4000))[0])
                    data = torch.cat([data, cold.reshape(len(x), -1, 4096)], -1)
                parts.append(data[mask.cuda()].half())
            good = torch.cat(parts).cpu() if parts else cache[:0]
            if not torch.isfinite(good).all():
                raise ValueError("nonfinite latent")
            sizes = torch.zeros(world, dtype=torch.long, device="cuda")
            sizes[rank] = len(good)
            dist.all_reduce(sizes)
            sizes = sizes.tolist()
            left = n + sum(sizes[:rank])
            cache[left : left + len(good)].copy_(good)
            n += sum(sizes)
            dist.barrier()
            cache_complete = offset + chunk >= rounds
            alignment = capacity if paired_cache else batch
            stop = n if offset + chunk >= rounds else n - (n - start) % alignment
            if not start_epoch:
                yield from shuffled(start, stop, epoch)
            elif not rank and offset % 320 == 0:
                print("rebuilding cache", n, count)
            start = stop
        print("cached blocks", n, "hours", n / 21600)

    best_mel = float("inf")

    def save():
        if rank:
            return
        tmp = root / "saving.tmp"
        torch.save(
            dict(
                model=m.state_dict(),
                flow_ema=shadow,
                optimizer=opt.state_dict(),
                epoch=progress,
                step=step,
                config=vars(a),
                det_weight=det_weight, det_ema=ema,
            ),
            tmp,
        )
        tmp.replace(root / "latest.pt")
        if a.archive_epochs and progress.is_integer() and int(progress) % a.archive_epochs == 0:
            archive = root / f"epoch-{int(progress)}.pt"
            if not archive.exists():
                os.link(root / "latest.pt", archive)
        if step % a.archive_steps == 0 or step in (1200,a.max_steps):
            archive = root / f"sweep-{step}.pt"
            if not archive.exists():
                os.link(root / "latest.pt", archive)
        if causal and step in (1024, 4096, 8192, 16384):
            torch.save(m.state_dict(), root / f"model-{step}.pt")

    rates = torch.tensor(a.rates, device="cuda")
    tic = time.monotonic()
    seen = 0
    if not rank and a.monitor_gpu:
        from audio_gpu_monitor import GpuMonitor
        monitor = GpuMonitor()
    if direct_stage:
        groups = [enc, decoder]
        clip_count = torch.zeros(2, device="cuda")
    if stage2 or split_flow or a.dual_history:
        flow_params = groups[2]
        clip_count = torch.zeros(3, device="cuda")
    if stage2 or direct_stage or split_flow or a.dual_history:
        clip_limits = (1., a.direct_grad_clip) if direct_stage else (1., 1., a.flow_grad_clip)
        clip_thresholds = torch.tensor(clip_limits, device="cuda")
    if a.dual_history:
        window = torch.zeros(2, 2, 64, 3, device="cuda")
    if observed:
        window = torch.zeros(2, 2, slots, 4 if direct_stage else 3, device="cuda")
    capacity = batch * a.accum
    if a.overfit_ref_clock:
        n = a.overfit_ref_clock
        cache_complete = True
    elif stream_latents:
        from audio_flow_stage import StreamingLatents
        n = count
        stream_cache = StreamingLatents(clips, cache, world, rank, max(1, 1040 // a.span))
        print("streaming cache on demand", n, "blocks", flush=True)
    elif start_epoch:
        for _ in batches(0):
            raise RuntimeError("unexpected training during cache rebuild")
        tic = time.monotonic()
    if fixed:
        # Repeated sequences see identical contexts even after shuffling across ranks.
        reset_mask = torch.rand(n, generator=torch.Generator().manual_seed(7301)) < a.reset_prob
        import hashlib
        audit = hashlib.sha256()
        audit_parts = []
    skip = round(resume_fraction * (n if start_epoch else count))
    if wide and skip:
        if skip % capacity or step != start_epoch * math.ceil(count/capacity) + skip // capacity:
            raise ValueError("Direct128 block cursor and optimizer step disagree")
        if not start_epoch:
            # Advance random resets and prefix draws for previously consumed microbatches.
            for _ in range(skip // batch):
                shape = (a.batch // length, length)
                torch.rand(shape, device="cuda", generator=resets)
                torch.randint(20, shape, device="cuda")
                torch.randint(1, slots+1, shape, device="cuda")
                if stage2:
                    # Replay time, noise and branch draws for the skipped batches.
                    sample_flow_time(shape, "cuda", a.flow_time_sampling or "uniform")
                    torch.randn((*shape, 32, 128), device="cuda")
                    torch.rand(shape, device="cuda")
        print("Direct128 resume",step,"skip",skip,"lr scale",a.direct_lr_scale)
    if a.flow_only_from:
        if skip % capacity or step != start_epoch * math.ceil(n/capacity) + skip // capacity:
            raise ValueError("cache layout does not match checkpoint progress")
        print("Flow-only fork", step, "skip blocks", skip, "trainable",
              sum(p.numel() for p in m.parameters() if p.requires_grad))
    if direct_stage:
        if not rank:
            samples = panels(a, codec, root)
            if not a.resume_epoch or fixed:
                baseline = evaluate_direct(m, codec, mel, samples, a.rates)
                best_mel = sum(baseline["mel/validation"]) / len(a.rates)
                progress = start_epoch + resume_fraction
                save()
                os.link(root / "latest.pt", root / "best-direct.pt")
                with (root/"metrics.jsonl").open("a") as stream:
                    print(json.dumps(dict(step=step, direct_panel=baseline)),file=stream)
                print("starting panel", baseline)
            else:
                with (root/"metrics.jsonl").open() as stream:
                    best_mel = min(sum(r["direct_panel"]["mel/validation"])/len(a.rates)
                                   for r in map(json.loads,stream) if "direct_panel" in r)
                if wide:
                    # A best checkpoint may have been committed before the log record.
                    with (root/"metrics.jsonl").open() as stream:
                        last = max(row["step"] for row in map(json.loads,stream))
                    if last < step:
                        panel = evaluate_direct(m, codec, mel, samples, a.rates)
                        with (root/"metrics.jsonl").open("a") as stream:
                            print(json.dumps(dict(step=step,direct_panel=panel)),file=stream)
                        score = sum(panel["mel/validation"])/len(a.rates)
                        if score < best_mel:
                            best_mel = score
                            link = root/"resume-best.tmp"
                            os.link(root/"latest.pt", link)
                            link.replace(root/"best-direct.pt")
        dist.barrier()
        tic = time.monotonic()
    if stage2:
        if not rank:
            samples = panels(a, codec, root)
            probe_panels = samples.copy()
            # Fixed short clips from both splits, keep the same excerpts across steps.
            for split, (z, x, lengths) in samples.items():
                indices = torch.linspace(0,len(lengths)-1,min(12,len(lengths))).long().tolist()
                samples[split] = (z[indices,:16], x[indices,:64000], [min(16,lengths[i]) for i in indices])
                print("panel subset", split, indices)
        dist.barrier()
        tic = time.monotonic()
    first_update = step + 1
    for epoch in range(start_epoch, a.epochs):
        epoch_sums=torch.zeros(5,device="cuda",dtype=torch.float64)
        blocks = 0
        done = skip if epoch == start_epoch else 0
        for z, total, valid_count, segment, reference in batches(epoch):
            if not blocks:
                step += 1
                opt.zero_grad(set_to_none=True)
                if scaled:
                    scale_sums = torch.zeros(5, device="cuda")
                logging = (done + capacity >= n or step == first_update or step % a.log_every == 0 or g1_eval(step) or step == a.max_steps
                           or (observed and (step % 100 == 0 or step == first_update))
                           or (direct_stage and cache_complete and done + capacity >= n))
                if logging:
                    fsq_stats = torch.zeros(3, device="cuda")
                    hist = torch.zeros(8192, device="cuda")
                    sums = torch.zeros(8, device="cuda")
            blocks += total
            done += total
            seen += total
            sync = blocks == capacity or total < batch or (epoch and done == n) or (not epoch and done == count)
            # On the first pass only the last chunk may end after invalid input rows.
            sync = sync or (not epoch and cache_complete and done == n)
            progress = epoch + done / (n if epoch else count)
            lr = g1_lr(step, a.peak_lr, a.warmup, a.max_steps)
            if fixed or (step == first_update and a.direct_resume_lr is not None):
                lr = a.direct_resume_lr
            opt.param_groups[0]["lr"] = lr
            if split_direct:
                opt.param_groups[1]["lr"] = lr * a.direct_lr_scale
            if split_flow:
                opt.param_groups[1]["lr"] = lr * (a.flow_peak_lr / a.peak_lr)
            if wide:
                # 10% per power through 64, 15% full, 15% uniform.
                u = torch.randint(20, z.shape[:-2], device="cuda")
                keep = torch.where(u < 17, 1 << (u // 2).clamp_max(7),
                                   torch.randint(1, slots+1, u.shape, device="cuda"))
            elif a.residual64:
                # 10% each for 1..32 powers of two, 25% full, 15% uniform.
                u = torch.randint(20, z.shape[:-2], device="cuda")
                keep = torch.where(u < 17, 1 << (u // 2).clamp_max(6),
                                   torch.randint(1, 65, u.shape, device="cuda"))
            elif a.prefix_mix:
                keep = torch.randint(1, 33, z.shape[:-2], device="cuda")
                keep.masked_fill_(torch.rand_like(keep, dtype=torch.float32) < 0.25, 32)
            else:
                keep = rates[torch.randint(len(a.rates), z.shape[:-2], device="cuda")]
            if direct_stage:
                deterministic = torch.ones_like(keep,dtype=torch.bool)
            else:
                t = sample_flow_time(z.shape[:-2], z.device, a.flow_time_sampling or "uniform")
                eps = torch.randn_like(z)
                deterministic = None
                if causal:
                    special = torch.rand_like(t) < (0.5 if a.residual64 else 0.25)
                    if a.schedule == "zero":
                        t = t.masked_fill(special, 0.)
                    elif a.schedule == "det":
                        deterministic = torch.zeros_like(special) if stage2 else special
            if a.monitor_fsq and logging:
                hook = m.encoder.fsq.register_forward_pre_hook(capture_fsq)
            with nullcontext() if sync else ddp.no_sync():
                if a.dual_history:
                    loss, ids = dual_loss(ddp, codec, mel, z, keep, t, eps, segment,
                                          reference, valid_count, a.mel_weight, window)
                    loss = loss * world / capacity
                else:
                    with torch.autocast("cuda", torch.bfloat16):
                        if causal:
                            period_pos=period_positions(valid_count, step, rank)
                            period_ix=(torch.arange(len(z),device=z.device)[:,None],period_pos)
                            result = (ddp(z, keep, segment) if direct_stage else
                                      ddp(z, keep, t, eps, segment, deterministic, endpoint=bool(mel), decoder_only_mel=a.decoder_only_mel, rollout_two=a.rollout_two, period_pos=period_pos))
                            err, ids = result[:2]
                            loss = (err * valid_count).sum() * world / capacity
                        else:
                            result = ddp(z, keep, t, eps, endpoint=bool(mel))
                            err, ids = result[:2]
                            loss = err[:valid_count].sum() * world / capacity
                        if mel:
                            # MSE-only still reports the same Mel metric, with no backward path.
                            pred = result[2].detach() if fixed == "mse" else result[2]
                            wav = codec.decode(codec.stats.restore(pred.reshape(-1, 1, 32, 128)))[0]
                    flow_loss = loss.detach()
                    if mel:
                        period_z=result[3]
                        period_wave=codec.decode(codec.stats.restore(period_z.reshape(-1,1,32,128).float()))[0]
                        period_ref=reference.reshape(*valid_count.shape,4000)[period_ix].reshape(-1,4000)
                        period_by_scale=multiscale_period(period_wave,period_ref)
                        # Weight each sequence by valid length, including the partial last update.
                        mask=valid_count[period_ix].float()
                        mass=(mask/mask.sum(1,keepdim=True).clamp_min(1))*valid_count.sum(1,keepdim=True)
                        period_scales=(period_by_scale*mass.reshape(-1,1)).sum(0)*world/capacity
                        period_term=a.period_weight*period_scales.mean()
                        per_block, wave_err, stft_err = f5_losses(mel,wav,reference.reshape(-1,4000))
                        per_block = per_block.reshape_as(err)
                        wave_loss = (wave_err.reshape_as(err)*valid_count).sum()*world/capacity
                        stft_loss = (stft_err.reshape_as(err)*valid_count).sum()*world/capacity
                        spectral = ((per_block * valid_count).sum() if causal else per_block[:valid_count].sum()) * world / capacity
                        mel_term = a.mel_weight * spectral
                        if a.flow_mel_weight is not None:
                            weights = torch.where(deterministic, a.mel_weight, a.flow_mel_weight)
                            mel_term = (per_block * valid_count * weights).sum() * world / capacity
                        if fixed == "mse":
                            mel_term = mel_term.new_zeros(())
                        wave_term = a.wave_mse_weight * wave_loss
                        stft_term = a.mrstft_weight * stft_loss
                        epoch_sums.add_(torch.stack((flow_loss, spectral.detach(),wave_loss.detach(),stft_loss.detach(),period_scales.detach().mean())).double())
                        probe_audio = logging and (step==first_update or step%100==0)
                        if probe_audio:
                            # Stop the diagnostic VJPs at the clean endpoint; do not run DDP hooks.
                            endpoint_grads = torch.stack([torch.autograd.grad(term,pred,retain_graph=True)[0].float().flatten() for term in (mel_term,wave_term,stft_term)])
                            period_grad=torch.autograd.grad(period_term,period_z,retain_graph=True)[0].float().square().sum()
                            gram = endpoint_grads @ endpoint_grads.T
                            del endpoint_grads
                        loss = loss + mel_term + wave_term + stft_term + period_term
                    if a.adaptive_det or a.det_weight != 1:
                        det_loss = (err * valid_count * deterministic).sum() * world / capacity
                        if a.adaptive_det and step % 100 == 0 and blocks == capacity:
                            other = loss - det_loss
                            norms = torch.stack([encoder_norm(det_loss), encoder_norm(other)])
                            ema = norms if ema is None else ema * .9 + norms * .1
                            det_weight = float((ema[1] / ema[0].clamp_min(1e-9)).clamp(1, 8))
                        loss = loss + (det_weight - 1) * det_loss
                if observed:
                    accumulate_observed(window, keep, valid_count, segment, deterministic, err, per_block,
                                            target=z if direct_stage else None)
                if scaled:
                    aux, moments, scale = result[3:]
                    aux_sum = (aux * valid_count).sum()
                    if a.residual_scale == "predict":
                        loss = loss + aux_sum * world / capacity
                    scale_sums[:2] += (moments * valid_count[...,None]).sum((0,1))
                    scale_sums[2] += aux_sum.detach()
                    scale_sums[3] += (scale * valid_count).sum()
                    scale_sums[4] += valid_count.sum()
                loss.backward()
            if a.monitor_fsq and logging:
                hook.remove()
                raw = fsq_inputs.pop().reshape(*keep.shape, slots, 5).float()
                mask = valid_count[..., None] & (torch.arange(slots, device="cuda") < keep[..., None])
                values = raw[mask]
                fsq_stats += torch.stack([values.square().sum(), (values.abs() > 4).sum().float(),
                                         (1 - values.tanh().square()).sum()])

            if logging:
                with torch.no_grad():
                    if not a.dual_history:
                        sums[0] += flow_loss * capacity / world
                        if mel:
                            sums[7] += mel_term.detach() * capacity / world
                            sums[1] += spectral.detach() * capacity / world
                        if a.reset_prob:
                            sums[2] += ((segment[:, 1:] != segment[:, :-1]) & valid_count[:, 1:]).sum()
                        if deterministic is not None:
                            sums[3] += (err * valid_count * ~deterministic).sum()
                            sums[4] += (err * valid_count * deterministic).sum()
                            sums[5] += (valid_count & deterministic).sum()
                    ids, keep = (ids[valid_count], keep[valid_count]) if causal else (ids[:valid_count], keep[:valid_count])
                    valid = ids[torch.arange(slots,device="cuda")[None] < keep[:,None]]
                    hist.scatter_add_(0,valid,torch.ones_like(valid,dtype=torch.float))
            if fixed:
                audit_parts.extend([v.detach().reshape(-1).short() for v in (result[1], keep, segment)])
                if sync and logging:
                    audit.update(torch.cat(audit_parts).cpu().numpy().tobytes())
                    audit_parts.clear()
                    print("fixed IDs", rank, step, audit.hexdigest(),flush=True)
            if not sync:
                continue
            if blocks != capacity:
                torch._foreach_mul_([p.grad for p in m.parameters() if p.grad is not None],capacity/blocks)
            if step == 1:
                for name, param in m.named_parameters():
                    if param.requires_grad and name in ("encoder.inp.weight", "flow.code.weight", "flow.id_embedding.weight"):
                        print("gradient", name, param.grad.norm().item())
            if a.monitor_fsq and logging:
                dist.all_reduce(fsq_stats)
            if stage2 or a.dual_history or split_flow or direct_stage:
                if fixed:
                    assert all(p.grad is None for p in enc)
                    assert all(p.grad is not None for p in decoder)
                    norms = torch.zeros(2,device="cuda")
                    norms[1] = torch.nn.utils.clip_grad_norm_(decoder, clip_limits[1], error_if_nonfinite=True)
                elif stage2 or a.flow_only_from:
                    if step == first_update:
                        assert all(p.grad is None for group in groups[:2] for p in group)
                        assert all(p.grad is not None for p in flow_params)
                        print("Flow gradients checked, Encoder and Direct frozen", rank)
                    norms = torch.zeros(3, device="cuda")
                    norms[2] = torch.nn.utils.clip_grad_norm_(flow_params, clip_limits[2], error_if_nonfinite=True)
                else:
                    norms = torch.stack([torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)
                                         for params, limit in zip(groups, clip_limits, strict=True)])
                norm = norms.norm()
                branch_norms = (norms[0], norms[1:].norm())
                clip_count += (norms > clip_thresholds)
            else:
                if a.monitor_fsq and logging:
                    branch_norms = torch.stack([grad_norm(enc), grad_norm(decoder)])
                if a.residual_scale == "predict":
                    torch.nn.utils.clip_grad_norm_(m.scale_head.parameters(), 1., error_if_nonfinite=True)
                    norm = torch.nn.utils.clip_grad_norm_(
                        [p for name,p in m.named_parameters() if not name.startswith("scale_head.")],
                        1., error_if_nonfinite=True)
                else:
                    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                if a.monitor_fsq:
                    clip_count += (norm > 1)
            if a.monitor_fsq:
                clip_steps += 1
            if scaled:
                if world > 1:
                    dist.all_reduce(scale_sums)
                scale_sums /= scale_sums[4].clone().clamp_min(1)
                if a.residual_scale == "ema":
                    m.scale_moments.lerp_(scale_sums[:2], .01)
            opt.step()
            if not rank and step==2:
                delta=(m.flow.velocity.weight.detach()-start_weight).abs().max().item()
                assert math.isfinite(delta) and delta>0
                print("G1 Flow head updated, max delta",delta,flush=True)
            if shadow is not None:
                torch._foreach_lerp_(list(shadow.values()), list(live.values()), 1 - a.flow_ema)
            used, blocks = blocks, 0
            if logging:
                dist.all_reduce(hist)
                if not a.dual_history:
                    dist.all_reduce(sums)
                metrics = {
                    "step":step, "train/epoch":progress, "train/lr":lr,
                    "train/update_blocks":used, "train/regression_mse":sums[0].item()/used,
                    "train/grad_norm":norm.item(), "train/active_ids":(hist>0).sum().item(),
                    "train/blocks_s":seen/(time.monotonic()-tic),
                }
                if split_direct:
                    metrics["train/direct_lr"] = opt.param_groups[1]["lr"]
                if split_flow:
                    metrics["train/flow_lr"] = opt.param_groups[1]["lr"]
                if stage2 or split_flow or a.dual_history or direct_stage:
                    for name, value, clipped in zip(("encoder","direct","flow"), norms, clip_count):
                        metrics[f"grad/{name}"] = value.item()
                        metrics[f"clip/{name}"] = clipped.item() / clip_steps
                if observed and (step == first_update or step % 100 == 0 or step == a.max_steps
                                 or (cache_complete and done == n)):
                    dist.all_reduce(window)
                    if not rank:
                        metrics["prefix"] = by_prefix(window.cpu())
                        metrics["prefix_source"] = "observed"
                    window.zero_()
                if a.dual_history:
                    if a.overfit_ref_clock:
                        metrics["schedule/epoch"] = progress
                        metrics["train/epoch"] = ((epoch-start_epoch)*n + done - skip)/count
                    metrics.pop("train/regression_mse")
                    reduced = window.clone()
                    dist.all_reduce(reduced)
                    metrics.update(summarize(reduced, a.mel_weight))
                    if step == first_update or step % 100 == 0 or (done == n and cache_complete):
                        if not rank:
                            metrics["prefix"] = by_prefix(reduced.cpu())
                        window.zero_()
                else:
                    if mel:
                        metrics["train/log_mel"] = sums[1].item()/used
                    if a.reset_prob:
                        metrics["train/internal_starts_per_block"] = sums[2].item()/used
                    if deterministic is not None:
                        metrics["train/flow_mse"] = sums[3].item()/max(used-sums[5].item(),1)
                        metrics["train/det_mse"] = sums[4].item()/max(sums[5].item(),1)
                        metrics["train/det_fraction"] = sums[5].item()/used
                    else:
                        metrics["train/flow_mse"] = metrics["train/regression_mse"]
                    metrics["train/loss"] = metrics["train/regression_mse"] + sums[7].item() / used
                extra = torch.cat([torch.stack([wave_loss.detach(),stft_loss.detach()]),period_scales.detach()]) * (capacity/world)
                dist.all_reduce(extra)
                wm, st, *period_values = (extra/used).tolist()
                period_value=sum(period_values)/len(period_values)
                metrics.update({"audio/period":period_value, "weighted/period":a.period_weight*period_value,
                                "weights/period":a.period_weight, "train/f5_loss":metrics["train/loss"]+a.wave_mse_weight*wm+a.mrstft_weight*st})
                metrics.update({"audio/period_"+str(ms)+"ms":value for ms,value in zip([20,40,80,160],period_values)})
                metrics.update({"audio/wave_mse":wm,"audio/mrstft":st,
                    "weighted/mel":sums[7].item()/used,
                    "weighted/wave_mse":a.wave_mse_weight*wm,"weighted/mrstft":a.mrstft_weight*st,
                    "weights/wave_mse":a.wave_mse_weight,"weights/mrstft":a.mrstft_weight})
                metrics["train/loss"] += a.wave_mse_weight*wm + a.mrstft_weight*st + a.period_weight*period_value
                if done==n:
                    dist.all_reduce(epoch_sums)
                    values=(epoch_sums*(capacity/world/n)).tolist()
                    assert all(math.isfinite(v) for v in values)
                    metrics.update({'epoch_mean/'+k:v for k,v in zip(('velocity_mse','log_mel','wave_mse','mrstft','period'),values)})
                    metrics['epoch_mean/loss']=sum(v*w for v,w in zip(values,[1.,a.mel_weight,a.wave_mse_weight,a.mrstft_weight,a.period_weight]))
                if probe_audio:
                    dist.all_reduce(period_grad)
                    metrics["endpoint_grad/period8"]=period_grad.sqrt().item()/world
                    dist.all_reduce(gram)
                    norms_audio=gram.diagonal().clamp_min(0).sqrt()
                    for tag,val in zip(("mel","wave_mse","mrstft"),norms_audio/world):
                        metrics["endpoint_grad/"+tag]=val.item()
                    metrics["endpoint_grad/wave_stft_cos"]=(gram[1,2]/(norms_audio[1]*norms_audio[2]).clamp_min(1e-20)).item()
                if a.monitor_fsq:
                    probs = hist / hist.sum().clamp_min(1)
                    rms2, saturated, slope = (fsq_stats / (5 * hist.sum().clamp_min(1))).tolist()
                    metrics.update({"train/fsq_input_rms": math.sqrt(rms2),
                                    "train/fsq_saturation_ratio": saturated,
                                    "train/fsq_mean_slope": slope,
                                    "train/fsq_entropy_bits": -(probs * probs.clamp_min(1e-12).log2()).sum().item(),
                                    "train/encoder_grad_norm": branch_norms[0].item(),
                                    "train/decoder_grad_norm": branch_norms[1].item(),
                                    "train/clip_ratio": clip_count.mean().item() / clip_steps})
                    clip_count.zero_()
                    clip_steps = 0
                if deterministic is not None and not a.dual_history:
                    metrics["train/det_weight"] = det_weight
                    metrics["train/unweighted_loss"] = metrics["train/loss"]
                    metrics["train/loss"] += (det_weight - 1) * sums[4].item() / used
                if scaled:
                    metrics["scale/used"] = scale_sums[3].item()
                    metrics["scale/observed_std"] = (scale_sums[1]-scale_sums[0].square()).clamp_min(0).sqrt().item()
                    metrics["scale/log_mse"] = scale_sums[2].item()
                    metrics["train/main_loss"] = metrics["train/loss"]
                    if a.residual_scale == "predict":
                        metrics["train/loss"] += metrics["scale/log_mse"]
                if not rank and a.monitor_gpu:
                    metrics.update(monitor.metrics())
                if direct_stage:
                    if fixed:
                        metrics["train/clip_ratio"] = metrics["clip/direct"]
                        metrics.pop("grad/encoder")
                        metrics.pop("clip/encoder")
                    metrics["direct_only"] = True
                    metrics.pop("train/flow_mse")
                    if not rank and (step % 500 == 0 or step in (100, a.max_steps) or (cache_complete and done == n)):
                        panel = evaluate_direct(m, codec, mel, samples, a.rates)
                        metrics["direct_panel"] = panel
                        score = sum(panel["mel/validation"])/len(a.rates)
                        if score < best_mel:
                            best_mel = score
                            save()
                            link = root/"direct-best.tmp"
                            os.link(root/"latest.pt", link)
                            link.replace(root/"best-direct.pt")
                elif stage2:
                    metrics["flow_only"] = True
                    if a.rollout_two:
                        metrics["train/endpoint_mse"] = metrics.pop("train/flow_mse")
                    if a.rollout_two or a.continuous_flow:
                        metrics["train/grad_scale"] = min(1., a.flow_grad_clip / max(metrics["grad/flow"], 1e-9))
                    for key in ("train/det_mse", "train/det_weight", "train/det_fraction"):
                        metrics.pop(key, None)
                    if g1_eval(step) or step == a.max_steps:
                        if not rank:
                            steps = (0, 8)
                            metrics.update(fixed_velocity(m,probe_panels,''))
                            panel = assess(m, codec, mel, samples, a.rates, steps)
                            if shadow is not None:
                                backup = {k:v.clone() for k,v in live.items()}
                                try:
                                    for k, v in live.items():
                                        v.copy_(shadow[k])
                                    metrics.update(fixed_velocity(m,probe_panels,'_ema'))
                                    smooth = assess(m, codec, mel, samples, a.rates, steps)
                                    panel.update({k+"_ema":v for k,v in smooth.items() if "_flow" in k})
                                finally:
                                    for k,v in live.items():
                                        v.copy_(backup[k])
                                    del backup
                            metrics["direct_panel"] = panel
                            for key,values128 in panel.items():
                                if '_flow8' in key:
                                    metrics['fixed128/'+key.replace('/','_')]=values128[-1]
                        dist.barrier()
                elif step == 1 or step % 1000 == 0:
                    if demo is not None and not rank:
                        if a.dual_history:
                            metrics.update(evaluate(m, codec, mel, *demo, a.rates))
                        else:
                            metrics.update(probe(m, codec, *demo, rates=a.rates))
                if (scaled or a.large120) and not rank and a.sweep_refs and (step == 1 or step % 1000 == 0):
                    from audio_scale_eval import compare
                    metrics.update(compare(m, codec, mel, Path(a.sweep_refs), root, step))
                if not rank and a.sweep_refs and step % 10000 == 0:
                    from sweep_audio_history import sweep
                    if a.dual_history:
                        import soundfile as sf
                        waves = [sf.read(Path(a.sweep_refs) / f"{j}-ref.wav",dtype="float32")[0] for j in (1,2,3)]
                        audio = torch.stack([torch.from_numpy(w) for w in waves]).cuda()
                        lat = codec.stats.normalize(codec.encode(audio)[0])
                        scores = evaluate(m, codec, mel, lat, audio, a.rates, root, step)
                        metrics.update({"eval_"+k:v for k,v in scores.items()})
                    else:
                        metrics.update(sweep(m, codec, mel, a.sweep_refs, root, step))
                    if a.residual64:
                        score = metrics["eval_mel/context_flow8_64" if a.dual_history else "sweep_mel/64"]
                        if score < best_mel:
                            best_mel = score
                            save()
                            link = root / "best.tmp"
                            os.link(root / "latest.pt", link)
                            link.replace(root / "best-flow64.pt")
                if not rank:
                    print(json.dumps(metrics))
                if not rank:
                    with (root / "metrics.jsonl").open("a") as f:
                        print(json.dumps(metrics), file=f)
                tic = time.monotonic()
                seen = 0
            if step == a.max_steps:
                save()
                dist.barrier()
                dist.destroy_process_group()
                print("finished", step)
                return
            if step % a.save == 0 or step in (60,120,1200):
                save()
        assert done == n and n > 0 and not blocks
    raise RuntimeError(f"Epoch cap reached before optimizer budget: {step}/{a.max_steps}")


if __name__ == "__main__":
    main()
