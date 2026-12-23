"""Factorized time attention. The flow reads only *earlier* clean blocks."""

import torch
from torch import nn
from torch.nn import functional as F
from .audio_tokenizer import AudioFlowTokenizer


class TemporalRead(nn.Module):
    """Attend along time per slot, interleaved with within-block self attention."""

    def __init__(self, d, source, limit):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.kv = nn.Linear(source, 256)
        self.out = nn.Linear(128, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(4, limit + 1))

    def forward(self, x, memory, seg):
        b, t, s, d = x.shape
        n = memory.size(1)
        # Strict inequality even when parallel training provides the whole clean target.
        i = torch.arange(n, device=x.device)
        delta = i[-t:, None] - i[None, :]
        allowed = (
            (seg[:, -t:, None] == seg[:, None, :])
            & (delta > 0)
            & (delta < self.bias.size(1))
        )
        bias = self.bias[:, delta.clamp(0, self.bias.size(1) - 1)][None]
        mask = bias.masked_fill(~allowed[:, None], float("-inf"))
        # Zero sentinel only on rows with no history.
        mask = torch.cat(
            [
                mask,
                torch.zeros_like(mask[:, :, :, :1]).masked_fill(
                    allowed.any(-1)[:, None, :, None], float("-inf")
                ),
            ],
            -1,
        )

        def heads(a):
            return (
                a.reshape(b, -1, s, 4, 32)
                .permute(0, 2, 3, 1, 4)
                .reshape(b, s * 4, -1, 32)
            )

        q = heads(self.q(x))
        k, v = [F.pad(heads(a), (0, 0, 0, 1)) for a in self.kv(memory).chunk(2, -1)]
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.repeat(1, s, 1, 1).to(q.dtype)
        )
        return x + self.out(
            a.reshape(b, s, 4, t, 32).permute(0, 3, 1, 2, 4).reshape(b, t, s, 128)
        )


class CausalAudioTokenizer(AudioFlowTokenizer):
    def __init__(self, length=64, id_embedding=False, mode_marker=False):
        super().__init__(id_embedding=id_embedding)
        self.length = length
        self.enc_read = TemporalRead(384, 384, length - 1)
        self.dec_read = TemporalRead(512, 134, length - 1)
        if mode_marker:
            self.deterministic_marker = nn.Parameter(torch.zeros(512))

    def quantize(self, z, seg):
        b, n = seg.shape
        e = self.encoder
        h = torch.cat(
            [e.inp(z.flatten(0, 1)) + e.pos, e.queries.expand(b * n, -1, -1)], 1
        )
        h = e.blocks[0](h, e.mask).reshape(b, n, 64, 384)
        h = self.enc_read(h, h, seg).flatten(0, 1)
        for layer in e.blocks[1:]:
            h = layer(h, e.mask)
        return e.fsq(e.out(h[:, 32:]).reshape(b, n, 32, 5))

    def memory(self, z, q, keep):
        valid = torch.arange(32, device=z.device) < keep[..., None]
        return torch.cat([z, q * valid[..., None], valid[..., None].float()], -1)

    def velocity(self, x, t, q, keep, mem, seg, ids=None, deterministic=None):
        b, n = x.shape[:2]
        f = self.flow
        phase = t.reshape(-1, 1) * f.freq
        time = f.time(torch.cat([phase.sin(), phase.cos()], -1))
        visible = torch.arange(32, device=x.device) < keep.reshape(-1, 1)
        codes = f.code(q.flatten(0, 1))
        if hasattr(f, "id_embedding"):
            codes = codes + f.id_embedding(ids.flatten(0, 1))
        if deterministic is not None:
            time = time + deterministic.reshape(-1, 1) * self.deterministic_marker
        codes = torch.where(visible[..., None], codes, f.blank)
        h = torch.cat([codes, f.noisy(x.flatten(0, 1))], 1) + f.pos + time[:, None]
        for j, layer in enumerate(f.blocks):
            h = layer(h)
            if j == 2:
                hist = self.dec_read(h[:, 32:].reshape(b, n, 32, 512), mem, seg)
                h = torch.cat([h[:, :32], hist.flatten(0, 1)], 1)
        return f.velocity(h[:, 32:]).float().reshape_as(x)

    def forward(self, z, keep, t, eps, seg, deterministic=None, endpoint=False):
        ids, q = self.quantize(z, seg)
        if deterministic is not None:
            t = t.masked_fill(deterministic, 0.)
            eps = eps.masked_fill(deterministic[..., None, None], 0.)
        x = eps.lerp(z, t[..., None, None])
        v = self.velocity(x, t, q, keep, self.memory(z, q, keep), seg, ids, deterministic)
        # With t=0 and eps=0 this is direct clean-latent regression.
        err = (v - (z - eps)).square().mean((-1, -2))
        if endpoint:
            return err, ids, x + (1 - t[..., None, None]) * v
        return err, ids

    @torch.no_grad()
    def encode(self, z, k=32, segments=None):
        if z.ndim != 4 or not 1 <= k <= 32:
            raise ValueError("expected [batch,time,32,128], k=1..32")
        seg = torch.zeros(z.shape[:2], device=z.device, dtype=torch.long)
        return self.quantize(z, seg if segments is None else segments)[0][..., :k]

    @torch.no_grad()
    def decode_block(self, ids, x, steps=8, history=None, segments=None):
        b, k = ids.shape
        if (
            not 1 <= k <= 32
            or steps < 1
            or ids.dtype not in (torch.int32, torch.int64)
            or not ((ids >= 0) & (ids < 8192)).all()
        ):
            raise ValueError("invalid FSQ prefix or step count")
        q = F.pad(self.encoder.fsq.unpack(ids), (0, 0, 0, 32 - k))[:, None]
        keep = ids.new_full((b, 1), k)
        blank = x.new_zeros((b, 1, 32, 134))
        mem = blank if history is None else torch.cat([history, blank], 1)
        seg = (
            ids.new_zeros(mem.shape[:2])
            if segments is None
            else segments[:, -mem.size(1) :]
        )
        x = x[:, None].float()
        padded = F.pad(ids, (0, 32 - k))[:, None]
        for i in range(steps):
            x = (
                x
                + self.velocity(x, x.new_full((b, 1), i / steps), q, keep, mem, seg, padded)
                / steps
            )
        mem[:, -1:] = self.memory(x, q, keep)
        return x[:, 0], mem[:, 1 - self.length :].contiguous()

    @torch.no_grad()
    def decode(self, ids, steps=8, noise=None, segments=None):
        if noise is None:
            noise = torch.randn(*ids.shape[:2], 32, 128, device=ids.device)
        history = None
        ys = []
        for i in range(ids.size(1)):
            y, history = self.decode_block(
                ids[:, i],
                noise[:, i],
                steps,
                history,
                None if segments is None else segments[:, : i + 1],
            )
            ys.append(y)
        return torch.stack(ys, 1)


class MusicMarkers:
    """Qwen control IDs surrounding each block. -1 is an absent control."""

    def __init__(self, tokenizer_dir):
        import json
        from pathlib import Path

        ids = json.loads((Path(tokenizer_dir) / "added_tokens.json").read_text())
        self.start, self.frame, self.end = [
            ids[f"<|music_{name}|>"] for name in ("start", "frame", "end")
        ]
        if len({self.start, self.frame, self.end}) != 3:
            raise ValueError("invalid music vocabulary")

    def pack(self, starts):
        starts = starts.bool().clone()
        starts[:, 0] = True
        ends = F.pad(starts[:, 1:], (0, 1), value=True)
        return torch.stack(
            [
                torch.where(starts, self.start, -1),
                torch.full_like(starts, self.frame, dtype=torch.long),
                torch.where(ends, self.end, -1),
            ],
            -1,
        )

    def segments(self, control):
        begin, frame, end = control.unbind(-1)
        reset = (begin == self.start) | F.pad(
            end[:, :-1] == self.end, (1, 0), value=True
        )
        return (reset | (frame != self.frame)).long().cumsum(1)
