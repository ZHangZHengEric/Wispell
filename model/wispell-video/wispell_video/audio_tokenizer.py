"""Audio prefix tokens over frozen 24-kHz continuous codec latents."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class FSQ(nn.Module):
    """One mixed-radix alphabet. No separate vocabulary per slot."""

    def __init__(self):
        super().__init__()
        levels = torch.tensor([8, 8, 8, 4, 4])
        self.register_buffer("levels", levels)
        self.register_buffer("stride", torch.tensor([1, 8, 64, 512, 2048]))

    def unpack(self, ids):
        digits = (ids[..., None] // self.stride) % self.levels
        return 2 * digits.float() / (self.levels - 1) - 1

    def forward(self, x):
        scaled = (x.float().tanh() + 1) * 0.5 * (self.levels - 1)
        hard = scaled.round()
        ids = (hard.long() * self.stride).sum(-1)
        ste = hard + (scaled - scaled.detach())
        return ids, 2 * ste / (self.levels - 1) - 1


def normalize_qk(q, k):
    """Per head, no learned gain. Keep SDPA inputs in their original dtype."""
    def norm(x):
        return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6).to(x.dtype)
    return norm(q), norm(k)


class Block(nn.Module):
    def __init__(self, d, *, qk_norm=False):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qk_norm = qk_norm
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(d * 4, d),
        )

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, n, 3, d // 64, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        if self.qk_norm:
            q, k = normalize_qk(q, k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class PrefixEncoder(nn.Module):
    def __init__(self, d=384, slots=32, depth=3):
        super().__init__()
        self.inp = nn.Linear(128, d)
        self.pos = nn.Parameter(torch.randn(1, 32, d) * 0.12)
        self.queries = nn.Parameter(torch.randn(1, slots, d) * 0.12)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 5))
        self.fsq = FSQ()
        mask = torch.ones(32 + slots, 32 + slots, dtype=torch.bool)
        mask[:32, 32:] = False
        mask[32:, 32:] = torch.ones(slots, slots, dtype=torch.bool).tril()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, z):
        x = torch.cat(
            [self.inp(z) + self.pos, self.queries.expand(z.size(0), -1, -1)], 1
        )
        for layer in self.blocks:
            x = layer(x, self.mask)
        return self.fsq(self.out(x[:, 32:]))


class PrefixDecoder(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.inp = nn.Linear(5, d)
        self.pos = nn.Parameter(torch.randn(1, 32, d) * 0.25)
        self.queries = nn.Parameter(torch.randn(1, 32, d) * 0.25)
        self.blank = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.Sequential(*(Block(d) for _ in range(5)), nn.LayerNorm(d))
        self.out = nn.Linear(d, 128)

    def forward(self, q, keep):
        q = F.pad(q, (0, 0, 0, 32 - q.size(1)))
        visible = torch.arange(32, device=q.device)[None, :] < keep[:, None]
        tokens = torch.where(visible[:, :, None], self.inp(q), self.blank) + self.pos
        y = self.blocks(torch.cat([tokens, self.queries.expand(q.size(0), -1, -1)], 1))
        return self.out(y[:, 32:]).float(), y


class FlowDecoder(nn.Module):
    """Conditional rectified flow from Gaussian noise to the remaining latent error."""

    def __init__(self, d=512):
        super().__init__()
        self.inp = nn.Linear(128, d)
        self.condition = nn.Linear(d, d)
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.Sequential(*(Block(d) for _ in range(5)), nn.LayerNorm(d))
        self.out = nn.Linear(d, 128)
        self.register_buffer(
            "freq", torch.logspace(0, 2, 64) * math.pi, persistent=False
        )

    def forward(self, x, t, cond):
        theta = t[:, None] * self.freq
        time = self.time(torch.cat([theta.sin(), theta.cos()], -1))
        y = self.condition(cond) + time[:, None]
        y = torch.cat([y[:, :32], y[:, 32:] + self.inp(x)], 1)
        return self.out(self.blocks(y)[:, 32:]).float() - x


class WispellAudioTokenizer(nn.Module):
    """Each [32,128] normalized latent spans 4000 samples. History stays in the codec."""

    def __init__(self):
        super().__init__()
        self.encoder = PrefixEncoder()
        self.decoder = PrefixDecoder()
        self.flow = FlowDecoder()
        self.register_buffer("scale", torch.ones(1, 1, 128))

    def encode(self, z, k=32):
        if not 1 <= k <= 32:
            raise ValueError("expected 1..32 slots")
        ids, _ = self.encoder(z.reshape(-1, 32, 128))
        return ids[:, :k].reshape(*z.shape[:-2], k)

    def decode(self, ids, steps=0, noise=None):
        k = ids.size(-1)
        if not 1 <= k <= 32 or steps < 0:
            raise ValueError("invalid prefix or step count")
        if (
            ids.dtype not in (torch.int32, torch.int64)
            or not ((ids >= 0) & (ids < 8192)).all()
        ):
            raise ValueError("expected integers in [0,8191]")
        q = self.encoder.fsq.unpack(ids.reshape(-1, k))
        base, cond = self.decoder(q, torch.full((len(q),), k, device=q.device))
        if steps:
            x = torch.randn_like(base) if noise is None else noise.reshape_as(base)
            for i in range(steps):
                x = x + self.flow(x, x.new_full((len(x),), i / steps), cond) / steps
            base = base + x * self.scale
        return base.reshape(*ids.shape[:-1], 32, 128)


class FullLatentFlow(nn.Module):
    """Generate all 32 acoustic positions, with no direct latent or residual branch."""

    def __init__(self, d=512, depth=8, slots=32, *, qk_norm=False):
        super().__init__()
        self.code = nn.Linear(5, d)
        self.noisy = nn.Linear(128, d)
        self.pos = nn.Parameter(torch.randn(1, 32 + slots, d) * 0.2)
        self.blank = nn.Parameter(torch.zeros(1, 1, d))
        self.time = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer(
            "freq", torch.logspace(0, 2, 64) * math.pi, persistent=False
        )
        self.blocks = nn.Sequential(*(Block(d, qk_norm=qk_norm) for _ in range(depth)), nn.LayerNorm(d))
        self.velocity = nn.Linear(d, 128)

    def forward(self, x, t, q, keep, ids=None):
        phase = t[:, None] * self.freq
        time = self.time(torch.cat([phase.sin(), phase.cos()], -1))
        visible = torch.arange(q.shape[1], device=x.device)[None, :] < keep[:, None]
        codes = self.code(q)
        if hasattr(self, "id_embedding"):
            codes = codes + self.id_embedding(ids)
        codes = torch.where(visible[..., None], codes, self.blank)
        h = torch.cat([codes, self.noisy(x)], 1) + self.pos + time[:, None]
        return self.velocity(self.blocks(h)[:, -32:]).float()


class AudioFlowTokenizer(nn.Module):
    """6 Hz, one shared FSQ alphabet. Only integer prefixes enter inference."""

    def __init__(self, id_embedding=False, slots=32, depth=8, *, encoder_width=384, encoder_depth=3, flow_width=512, flow_qk_norm=False):
        super().__init__()
        self.encoder = PrefixEncoder(d=encoder_width, slots=slots, depth=encoder_depth)
        self.flow = FullLatentFlow(d=flow_width, depth=depth, slots=slots, qk_norm=flow_qk_norm)
        if id_embedding:
            self.flow.id_embedding = nn.Embedding(8192, flow_width)
            nn.init.normal_(self.flow.id_embedding.weight, std=0.1)

    def forward(self, z, keep, t, eps, endpoint=False):
        ids, q = self.encoder(z)
        x = eps.lerp(z, t[:, None, None])
        v = self.flow(x, t, q, keep, ids)
        err = (v - (z - eps)).square().mean((1, 2))
        if endpoint:
            return err, ids, x + (1 - t[:, None, None]) * v
        return err, ids

    @torch.no_grad()
    def encode(self, z, k=32):
        if not 1 <= k <= 32 or z.shape[-2:] != (32, 128):
            raise ValueError("expected [...,32,128] and 1..32 slots")
        return self.encoder(z.reshape(-1, 32, 128))[0][:, :k].reshape(*z.shape[:-2], k)

    @torch.no_grad()
    def decode(self, ids, steps=8, noise=None):
        k = ids.size(-1)
        if (
            not 1 <= k <= 32
            or steps < 1
            or ids.dtype not in (torch.int32, torch.int64)
            or not ((ids >= 0) & (ids < 8192)).all()
        ):
            raise ValueError(
                "expected 1..32 integer IDs in [0,8191] and positive steps"
            )
        q = F.pad(self.encoder.fsq.unpack(ids.reshape(-1, k)), (0, 0, 0, 32 - k))
        keep = torch.full((len(q),), k, device=q.device)
        x = (
            torch.randn(len(q), 32, 128, device=q.device)
            if noise is None
            else noise.reshape(len(q), 32, 128).float()
        )
        packed_ids = F.pad(ids.reshape(-1, k), (0, 32 - k))
        for i in range(steps):
            x = x + self.flow(x, x.new_full((len(q),), i / steps), q, keep, packed_ids) / steps
        return x.reshape(*ids.shape[:-1], 32, 128)
