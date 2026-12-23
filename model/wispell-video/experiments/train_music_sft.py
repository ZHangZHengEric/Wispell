"""Music-only Wispell SFT. One conversation per forward, no cross-song state."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from wispell_video.audio_dit import AudioDiT, velocity, sample_next
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from wispell.audio_sft import AUDIO, load_audio_example
from wispell.moe import register_moe
from wispell_video.omni_v2 import Config, OmniV2


class Adapter(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.up(self.down(x.float())).to(x.dtype)


class FrozenMusic(nn.Module):
    """One normalized 32 x 128 codec block per causal LM position."""
    sequence = OmniV2.sequence
    text_logits = OmniV2.text_logits

    def __init__(self, path):
        super().__init__()
        from wispell_video.continuous_codecs import ContinuousAudioCodec
        from wispell_video.omni_v2 import Sound
        self.config = Config()
        self.audio = ContinuousAudioCodec()
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.audio.load_state_dict(state["model"], strict=True)
        self.audio.requires_grad_(False).eval()
        if not self.audio.stats.updates.item():
            raise ValueError("Missing channel statistics")
        self.codec_step = state["step"]
        c = self.config
        self.sound = Sound(c)
        del self.sound.embed, self.sound.encoder
        self.sound.compress = nn.Linear(4096, c.width, bias=False)
        self.sound.memory = nn.Linear(128, c.audio)
        self.sound.read = nn.Linear(c.audio, 128)
        self.sound.flow = AudioDiT(c.width, c.audio, channels=128)

    def train(self, mode=True):
        super().train(mode)
        self.audio.eval()
        return self

    def decode_audio(self, z):
        return self.audio.decode(self.audio.stats.restore(z)[None])[0].reshape(-1, 4000)


def assemble(args):
    frozen = args.codec is not None
    if frozen:
        net = FrozenMusic(args.codec)
    else:
        state = torch.load(args.omni, weights_only=True, map_location="cpu", mmap=True)
        net = OmniV2(Config(**state["config"]["model"]))
        net.load_state_dict(state["model"], strict=True)
    register_moe()
    lm, info = AutoModelForCausalLM.from_pretrained(
        args.llm, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.values()) or len(lm.model.layers) != 4 or lm.config.hidden_size != net.config.width:
        raise RuntimeError(f"Check Micro weights and dimensions: {info}")
    net.lm = lm.requires_grad_(False)
    for layer in lm.model.layers:
        for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, key, Adapter(getattr(layer.self_attn, key)))
    if frozen:
        net.train()
        lm.eval()
        print("Frozen codec step", net.codec_step, "Micro layers", len(lm.model.layers), flush=True)
        return net.cuda()
    if not (net.config.paired_audio and net.config.native_codec):
        raise ValueError("Expected the normalized, paired Omni audio checkpoint")
    # Legacy reconstruction checkpoints do not contain the denoiser.
    if not net.config.audio_dit:
        net.sound.flow = AudioDiT(net.config.width, net.config.audio)
    else:
        print("Loaded pretrained Audio DiT from Omni", flush=True)
    net.train()
    lm.eval()  # Freeze dropout and routing state, adapters still receive gradients.
    print("Omni step", state["step"], "Micro layers", len(lm.model.layers), flush=True)
    return net.cuda()


def targets(example, ids):
    p = example["audio_position"]
    labels = example["labels"]
    if p < 1 or [(i, x) for i, x in enumerate(labels) if x != -100] != [
            (p, ids[0]), (p + 1, ids[1])]:
        raise ValueError("Expected only assistant audio and turn end")
    if example["input_ids"][p:p+2] != list(ids):
        raise ValueError("Misaligned assistant tokens")
    return example["input_ids"][:p+1]


def context(net, prefix, wave, probe=False):
    if len(prefix) + len(wave) > net.lm.config.max_position_embeddings:
        raise ValueError("Music turn exceeds Micro context")
    if isinstance(net, FrozenMusic):
        with torch.no_grad():
            raw = net.audio.encode(wave.reshape(1, -1))[0][0]
            z = net.audio.stats.normalize(raw)
        if probe:
            z.requires_grad_(True)
        code = net.sound.compress(z.flatten(1))
    else:
        raw = net.audio.encode(wave)
        z = net._audio_grid(raw)
        code = net.sound.pack(net.sound.condition(z), z)
    hidden, _ = net.sequence([prefix, code])
    return hidden[len(prefix)-2], hidden[len(prefix)-1:], z, raw


def objective(net, prefix, wave, valid, ids, measure=False):
    start, h, z, raw = context(net, prefix, wave)
    target = z.detach()
    noise = torch.randn_like(target)
    t = torch.rand(len(z), device=z.device)
    state = noise.lerp(target, t[:, None, None])
    v = velocity(net.sound, h[:-1], state, t, z)
    # The final 125-sample projection may be partially padded.
    weight = valid.view(len(z), 32, 125).float().mean(-1)
    sound = ((v - (target - noise)).square().mean(-1) * weight).sum() / weight.sum()
    x = wave[valid]
    frozen = isinstance(net, FrozenMusic)
    if frozen:
        with torch.no_grad():
            direct = net.decode_audio(z)[valid]
    else:
        direct = net.audio.decode(raw).float()[valid]
    codec = F.l1_loss(direct, x)
    markers = prefix.new_tensor(ids)
    start_ce = F.cross_entropy(net.text_logits(start[None]).float(), markers[:1])
    # Within an audio span the only legal decisions are continue and end.
    head = net.lm.get_output_embeddings().weight.index_select(0, markers)
    stop = F.linear(h, head).float()
    labels = prefix.new_zeros(len(h))
    labels[-1] = 1
    stop_ce = F.cross_entropy(stop, labels)
    loss = sound + (0 if frozen else codec) + 0.01 * (start_ce + stop_ce)
    with torch.no_grad():
        stats = torch.stack([loss, sound, codec, start_ce, stop_ce, x.square().sum(),
                             (direct-x).square().sum(), (target.square()*weight[...,None]).sum(),
                             weight.sum()*target.size(-1)])
        metrics = {}
        if measure:
            # Fixed noise, true history. No clean current block enters the sampler.
            n = min(32, len(z))
            gen = torch.Generator(device=z.device).manual_seed(42)
            y = torch.randn(z[:n].shape, device=z.device, generator=gen)
            for i in range(8):
                y = y + velocity(net.sound, h[:n], y, t[:n].new_full((n,), i/8), z[:n])/8
            audio = net.decode_audio(y).float()[valid[:n]]
            ref = wave[:n][valid[:n]]
            metrics["train_eval/audio/sample8_rms_ratio"] = (audio.norm()/ref.norm().clamp_min(1e-8)).item()
            metrics["train_eval/audio/sample8_snr"] = (20*torch.log10(
                (ref.norm()+1e-8)/((audio-ref).norm()+1e-8))).item()
    return loss, stats, metrics


def check(net, prefix, wave, example, ids):
    invalid = dict(example, labels=list(example["labels"]))
    invalid["labels"][0] = 0
    try:
        targets(invalid, ids)
    except ValueError:
        pass
    else:
        raise AssertionError("Prompt labels accepted")
    x = wave[:40].repeat(40//len(wave)+1, 1)[:40]
    k = 32
    with torch.autocast("cuda", torch.bfloat16):
        _, h, z, _ = context(net, prefix, x, probe=True)
        noise = torch.randn_like(z)
        t = torch.zeros(len(z), device=z.device)
        v = velocity(net.sound, h[:-1], noise, t, z)
        grad = torch.autograd.grad(v[k].square().sum(), z)[0]
        if grad[k:].count_nonzero() or not grad[:k].count_nonzero():
            raise AssertionError("Noncausal or missing history gradients")
    with torch.no_grad():
        # Isolate the head in FP32. Compare parallel training and one-block sampling.
        h = h[:-1].float()
        a = velocity(net.sound, h, noise, t, z)
        z2 = z.clone()
        z2[k:] = torch.randn_like(z2[k:])
        b = velocity(net.sound, h, noise, t, z2)
        torch.testing.assert_close(a[:k+1], b[:k+1])
        if torch.equal(a[k+1:], b[k+1:]):
            raise AssertionError("History not used")
        for j in (0, 1, 31, 32):
            y = sample_next(net.sound, h[j:j+1], z[:j], noise[j:j+1], steps=1)
            torch.testing.assert_close(y, noise[j:j+1]+a[j:j+1], atol=1e-4, rtol=1e-4)
        rev = sample_next(net.sound, h[k:k+1], z[:k].flip(0), noise[k:k+1], steps=1)
        delta = (rev-y).abs().mean().item()
        if delta < 1e-7:
            raise AssertionError("No history order sensitivity")
    print("PASS assistant mask, causal gradients, sampler parity, reversed history delta", delta, flush=True)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--codec", type=Path)
    source.add_argument("--omni", type=Path)
    for name in ("llm", "data", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.llm, local_files_only=True)
    ids = tok.convert_tokens_to_ids([AUDIO, "<|im_end|>"])
    with (args.data / "train.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["source"] in
                {"Muse", "udio_dataset", "MusicBench"} and r["split"] == "train"]
    random.Random(args.seed).shuffle(rows)
    total = math.ceil(len(rows) / args.accum)
    print("songs/segments", len(rows), "updates", total, flush=True)
    net = assemble(args)
    groups = (("lora", net.lm, 1e-4), ("sound", net.sound, 2e-5), ("codec", net.audio, 1e-5))
    if args.codec:
        groups = (groups[0], ("sound", net.sound, 1e-4))
    opt = torch.optim.AdamW([
        dict(params=[p for p in m.parameters() if p.requires_grad], peak=lr, name=name)
        for name, m, lr in groups], fused=True)
    print("trainable", {g["name"]: sum(p.numel() for p in g["params"])
                        for g in opt.param_groups}, flush=True)
    if args.check_only:
        rows = [max(rows, key=lambda r: r["end_s"]-r["start_s"])]
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    for step, offset in enumerate(range(0, len(rows), args.accum), 1):
        begin = time.monotonic()
        batch = rows[offset:offset+args.accum]
        opt.zero_grad(set_to_none=True)
        sums, blocks = 0, 0
        for j, row in enumerate(batch):
            e = load_audio_example(row, args.data, tok, net.lm.config.max_position_embeddings)
            prefix = torch.tensor(targets(e, ids), device="cuda")
            wave = torch.from_numpy(e["audio_blocks"]).cuda()
            valid = torch.from_numpy(e["audio_valid"]).cuda()
            blocks += len(wave)
            if step == 1 and j == 0:
                check(net, prefix, wave, e, ids)
            with torch.autocast("cuda", torch.bfloat16):
                loss, stats, probe = objective(net, prefix, wave, valid, ids,
                                               j == 0 and (step == 1 or step % 32 == 0))
                if j == 0:
                    metrics = probe
            (loss / len(batch)).backward()
            sums = sums + stats
        for g in opt.param_groups:
            norm = nn.utils.clip_grad_norm_(g["params"], 1., error_if_nonfinite=True)
            if step == 1 and norm.item() == 0:
                raise RuntimeError("No gradient for " + g["name"])
            g["lr"] = g["peak"] * min(step / 100, 1.) * (0.55 + 0.45 * math.cos(math.pi*step/total))
            metrics["train/grad_"+g["name"]] = norm.item()
            metrics["train/lr_"+g["name"]] = g["lr"]
        if step == 1:
            modules = [net.sound.flow, net.sound.cross, net.sound.compress]
            if args.codec:
                if net.audio.training or any(p.requires_grad or p.grad is not None for p in net.audio.parameters()):
                    raise RuntimeError("Codec must be frozen")
                print("PASS codec frozen, assistant-only SFT", flush=True)
            else:
                modules.extend([net.audio.analysis, net.audio.synthesis])
            for module in modules:
                if not any(p.grad is not None and p.grad.count_nonzero() for p in module.parameters()):
                    raise RuntimeError("Disconnected module: " + type(module).__name__)
        opt.step()
        power = sums.new_zeros(2, 2)
        power[1] = sums[-2:]
        if not args.codec:
            net.update_power(power)
        for key, val in zip(("loss", "velocity_mse", "codec_l1", "start_ce", "stop_ce"), sums[:5]):
            metrics["train/"+key] = val.item()/len(batch)
        metrics["train_eval/audio/codec_snr"] = (10*((sums[5]+1e-12)/(sums[6]+1e-12)).log10()).item()
        metrics.update({"step": step, "train/epoch": (offset+len(batch))/len(rows),
                        "train/blocks": blocks, "train/seconds": time.monotonic()-begin,
                        "train/peak_gib": torch.cuda.max_memory_allocated()/2**30})
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        if args.check_only:
            return
        with (args.output / "metrics.jsonl").open("a") as f:
            print(line, file=f)
        if step == 8 or step % 128 == 0 or step == total:
            path = args.output / "checkpoint.pt"
            torch.save(dict(step=step, args={k:str(v) for k,v in vars(args).items()},
                            optimizer=opt.state_dict(), latent_power=getattr(net, "latent_power", None),
                            trainable={k:p.detach() for k,p in net.named_parameters()
                                       if p.requires_grad and (k.startswith(("audio.", "sound.", "lm.")))}),
                       path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
