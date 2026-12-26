"""Stage one of residual FSQ training. No Flow parameters or Flow calls."""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from wispell_video.audio_tokenizer import PrefixEncoder, FullLatentFlow
from wispell_video.causal_audio import CausalAudioTokenizer, TemporalRead


class DirectStage(CausalAudioTokenizer):
    """The four unchanged 304M submodules, sharing the original inference methods."""
    def __init__(self, length=128, history=16, slots=64):
        nn.Module.__init__(self)
        self.length, self.history_blocks = length, history
        if slots not in (64, 128):
            raise ValueError("Direct supports 64 or 128 slots")
        self.slots, self.memory_dim = slots, 128 + 6 * (slots // 32)
        self.residual, self.direct_same_layer, self.residual_scale = True, False, "none"
        self.encoder = PrefixEncoder(d=512, slots=slots, depth=6)
        self.enc_read = TemporalRead(512, 512, history)
        self.direct = FullLatentFlow(depth=7, slots=slots)
        self.direct_read = TemporalRead(512, self.memory_dim, history)

    def forward(self, z, keep, seg):
        ids, q = self.quantize(z, seg)
        base = self.velocity(torch.zeros_like(z), z.new_zeros(keep.shape), q, keep,
                             self.memory(z, q, keep), seg, direct=True)
        return (base-z).square().mean((-1, -2)), ids, base

    def decode(self, ids, steps=0, noise=None, segments=None):
        if steps:
            raise ValueError("Direct-only checkpoint cannot sample Flow")
        if noise is None:
            noise = torch.zeros(*ids.shape[:2], 32, 128, device=ids.device)
        return super().decode(ids, 0, noise, segments)


def restore_stage(model, opt, path):
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    cfg = ck["config"]
    if (not cfg["large120"] or cfg.get("direct_same_layer") or
            cfg["history_blocks"] != model.history_blocks or not cfg["residual64"]):
        raise ValueError("incompatible Direct model")
    state = ck["model"]
    names = list(dict(model.named_parameters()))
    model.load_state_dict({n:state[n] for n in model.state_dict()}, strict=True)
    # Legacy AdamW used module order. Its only persistent buffers were FSQ constants.
    old = ck["optimizer"]
    group, = old["param_groups"]
    keys = [n for n in state if n not in ("encoder.fsq.levels", "encoder.fsq.stride")]
    mapping = dict(zip(keys, group["params"], strict=True))
    ids = [mapping[n] for n in names]
    for n, i in zip(names, ids):
        if old["state"][i]["exp_avg"].shape != state[n].shape:
            raise ValueError(f"Adam state mismatch for {n}")
    opt.load_state_dict({"state":{i:old["state"][i] for i in ids},
                         "param_groups":[dict(group, params=ids)]})
    return ck["step"], ck["epoch"], group["lr"]


@torch.no_grad()
def panels(args, codec, root):
    from eval_audio_holdout import selections
    result, manifest = {}, []
    for split in ("train", "validation"):
        clips, lengths = [], []
        for source, _, _, wave, filename, start in selections(copy.copy(args), panel=split):
            n = wave.numel() // 4000
            if not n:
                continue
            manifest.append([split,source,filename,start,n])
            clips.append(torch.nn.functional.pad(wave[:,:4000*n], (0,4000*(48-n))))
            lengths.append(n)
        if not clips:
            raise ValueError("empty evaluation split")
        x = torch.cat(clips).cuda()
        z = torch.cat([codec.stats.normalize(codec.encode(v)[0]) for v in x.split(4)])
        result[split] = (z, x, lengths)
    (root/"panel.json").write_text(json.dumps(manifest))
    return result


@torch.inference_mode()
def evaluate_direct(model, codec, mel, samples, rates):
    # One independent stream per recording. No teacher forcing in the decoder.
    result = {}
    for split, (z, x, lengths) in samples.items():
        ids = model.encode(z)
        snrs, mels, mses = [], [], []
        for rate in rates:
            pred = model.decode(ids[..., :rate])
            valid = torch.arange(z.shape[1],device=z.device)[None] < torch.tensor(lengths,device=z.device)[:,None]
            mses.append((pred-z).square().mean((-1,-2))[valid].mean().item())
            y = torch.cat([codec.decode(codec.stats.restore(v))[0] for v in pred.split(4)])
            values = []
            for n in sorted(set(lengths)):
                ix = [i for i,l in enumerate(lengths) if l == n]
                a, b = x[ix,:4000*n], y[ix,:4000*n]
                snr = 20*torch.log10(a.norm(dim=1).clamp_min(1e-9)/(a-b).norm(dim=1).clamp_min(1e-9))
                values.append(torch.stack((snr,mel(b,a))))
            s, l = torch.cat(values,1).mean(1).tolist()
            snrs.append(s)
            mels.append(l)
        result["mse/"+split] = mses
        result["snr/"+split] = snrs
        result["mel/"+split] = mels
    return result

@torch.no_grad()
def widen_direct(model, path):
    """Preserve old prefix queries and move the 32 latent positions to the new tail."""
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    old = ck["model"]
    if model.slots != 128 or old["encoder.queries"].shape[1] != 64:
        raise ValueError("expected 64 to 128 Direct transfer")
    state = model.state_dict()
    if set(state) != set(old):
        raise ValueError("not a Direct-only checkpoint")
    for key, target in state.items():
        src = old[key]
        if key == "encoder.queries":
            target[:, :64].copy_(src)
        elif key == "direct.pos":
            target[:, :64].copy_(src[:, :64])
            target[:, 128:].copy_(src[:, 64:])
        elif key == "direct_read.kv.weight":
            target.zero_()
            target[:, :140].copy_(src)
        else:
            assert target.shape == src.shape, key
            target.copy_(src)
    return ck["step"], ck["epoch"]
