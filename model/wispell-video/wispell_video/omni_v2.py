"""Omni V2. A row is one time position; history is always local to one source."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .reconstruction import OverlapRepair
from .motion_decoder import GridDetailDecoder


@dataclass(frozen=True)
class Config:
    width: int = 4096
    read: int = 512
    queries: int = 16
    read_layers: int = 4
    dit: int = 768
    depth: int = 16
    audio: int = 256
    # Codec units per unit of the normalized diffusion state.
    scale: float = 0.25
    audio_slots: bool = False
    paired_audio: bool = False
    normalized_reconstruction: bool = False
    native_codec: bool = False
    layerwise_condition: bool = False
    audio_dit: bool = False


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        u = x.float()
        return (
            self.weight * u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)
        ).to(x.dtype)


class FF(nn.Module):
    def __init__(self, d, inner):
        super().__init__()
        self.up = nn.Linear(d, 2 * inner, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


def coords(z, start=0):
    n, f, h, w, _ = z.shape
    axes = [
        torch.arange(k, device=z.device, dtype=torch.float32) for k in (n * f, h, w)
    ]
    axes[0] += start
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(n, f, h * w, 3)


def rotor(pos, dim):
    # Split rotary pairs across time, y and x.
    p = torch.arange(dim // 2, device=pos.device)
    angle = pos[..., p % 3] * (10000.0 ** (-(p // 3).float() / math.ceil(dim / 6)))
    return angle.cos().unsqueeze(-3), angle.sin().unsqueeze(-3)


def rotate(x, phase):
    if phase is None:
        return x
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    c, s = [t.to(x.dtype) for t in phase]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.heads = heads
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)

    def forward(self, x, source=None, *, phase=None, key_phase=None, mask=None):
        q = rotate(self.split(self.q(x)), phase)
        k, v = self.kv(x if source is None else source).chunk(2, -1)
        k = rotate(self.split(k), phase if source is None else key_phase)
        if mask is not None:
            # Empty rows have zero attention even on older SDPA kernels.
            empty = ~mask.any(-1, keepdim=True)
            mask = mask | empty
        y = F.scaled_dot_product_attention(q, k, self.split(v), attn_mask=mask)
        if mask is not None:
            y = y.masked_fill(empty, 0)
        return self.out(y.transpose(-3, -2).flatten(-2))


class ReadBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cross = Attention(d, 8)
        self.attn = Attention(d, 8)
        self.ff = FF(d, 3 * d)
        self.norms = nn.ModuleList(Norm(d) for _ in range(3))

    def forward(self, q, features, phase):
        q = q + self.cross(self.norms[0](q), features, key_phase=phase)
        q = q + self.attn(self.norms[1](q))
        return q + self.ff(self.norms[2](q))


class Compressor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input = nn.Linear(256, c.read)
        self.queries = nn.Parameter(torch.randn(c.queries, c.read) * 0.02)
        self.blocks = nn.ModuleList(ReadBlock(c.read) for _ in range(c.read_layers))
        self.output = nn.Sequential(
            Norm(c.read), nn.Flatten(1), nn.Linear(c.queries * c.read, c.width)
        )

    def forward(self, z):
        features = self.input(z.flatten(1, 3))
        phase = rotor(coords(z[:1]).flatten(1, 2), features.size(-1) // 8)
        q = self.queries.expand(len(z), -1, -1)
        for block in self.blocks:
            q = block(q, features, phase)
        return self.output(q)


class VisualCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.analysis = nn.Conv2d(3, 256, 16, stride=16, bias=False)
        self.synthesis = nn.ConvTranspose2d(256, 3, 16, stride=16, bias=False)
        nn.init.orthogonal_(self.analysis.weight)
        with torch.no_grad():
            self.synthesis.weight.copy_(self.analysis.weight)
        self.repair = OverlapRepair(256)
        self.repair.grid_detail = GridDetailDecoder()

    def encode(self, x):
        # RGB floats [blocks, frames, 3, H, W] in [0,1].
        n, f, _, h, w = x.shape
        features = self.analysis(
            F.pad(x.flatten(0, 1) - 0.5, (0, -w % 16, 0, -h % 16), mode="replicate")
        )
        return features.movedim(1, -1).unflatten(0, (n, f))

    def decode(self, z, size):
        f = z.flatten(0, 1).movedim(-1, 1).contiguous()
        y = self.repair(f, self.synthesis(f).float() + 0.5)
        return y[..., : size[0], : size[1]].unflatten(0, z.shape[:2])


class AudioCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.analysis = nn.Linear(125, 64, bias=False)
        self.synthesis = nn.Linear(64, 125, bias=False)
        nn.init.orthogonal_(self.analysis.weight)
        with torch.no_grad():
            self.synthesis.weight.copy_(self.analysis.weight.T)

    def encode(self, wave):
        return self.analysis(wave.reshape(-1, 32, 125))

    def decode(self, z):
        return self.synthesis(z).flatten(1)


class Sound(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.audio
        self.pos = nn.Parameter(torch.randn(32, d) * 0.02)
        self.embed = nn.Linear(64, d)
        self.encoder = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d, 8, 4 * d, dropout=0, batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.compress = nn.Linear(32 * d, c.width)
        self.out = nn.Linear(c.width, 32 * d)
        self.memory = nn.Linear(64, d)
        self.cross = Attention(d, 8)
        self.self_attn = Attention(d, 8)
        self.ff = FF(d, 3 * d)
        self.read = nn.Linear(d, 64)
        self.norm = Norm(d)

        self.join = self.local = None
        if c.paired_audio:
            if c.audio_slots or c.width < 2048 or d < 64:
                raise ValueError("Paired dense audio requires ungrouped width >= 2048 and audio >= 64")
            self._init_paired()
        if c.audio_slots:
            if c.width % 32 or c.width < 32 * 64:
                raise ValueError("Need 32 audio slots of at least 64 channels")
            dslot = c.width // 32
            self.join = nn.Linear(64 + dslot, dslot, bias=False)
            self.local = nn.Linear(dslot, 64, bias=False)
            # Paired at initialization only. No fixed channel partition.
            with torch.no_grad():
                basis = nn.init.orthogonal_(torch.empty(dslot, dslot))
                self.join.weight[:, :64].copy_(basis[:, :64])
                self.join.weight[:, 64:].copy_(basis[:, 64:] @ basis[:, 64:].T)
                self.local.weight.copy_(basis[:, :64].T)

    @torch.no_grad()
    def _init_paired(self):
        # Dense isometry across ALL samples in the block. Only the initial
        # weights are paired: no tying, slicing or grouped projection at runtime.
        u = nn.init.orthogonal_(torch.empty_like(self.embed.weight))
        r = nn.init.orthogonal_(self.compress.weight.new_empty(self.compress.out_features, 2048))
        self.embed.weight.copy_(u)
        self.read.weight.copy_(u.T)
        self.compress.weight.copy_((r.view(-1, 32, 64) @ u.T).flatten(1))
        self.out.weight.copy_(self.compress.weight.T)
        self.pos.zero_()
        for layer in (self.embed, self.read, self.compress, self.out):
            layer.bias.zero_()
        for layer in self.encoder:
            for projection in (layer.linear2, layer.self_attn.out_proj):
                projection.weight.zero_()
                projection.bias.zero_()
        self.self_attn.out.weight.zero_()
        self.cross.out.weight.zero_()
        self.ff.down.weight.zero_()

    def pack(self, code, z):
        if self.join is None:
            return code
        slots = code.unflatten(-1, (32, -1))
        context = F.layer_norm(slots, (slots.size(-1),))
        return self.join(torch.cat((z, context), -1)).flatten(1)

    def condition(self, z):
        return self.compress(self.encoder(self.embed(z) + self.pos).flatten(1))

    def forward(self, code, z=None, history=None, valid=None):
        x = self.out(code).unflatten(-1, (32, -1)) + self.pos
        x = x + self.self_attn(self.norm(x))
        if z is not None:
            old = z[:0] if history is None else history
            mem = torch.cat((old, z[:-1]))
            if len(mem):
                keep = torch.arange(len(mem), device=x.device)[None, :] < torch.arange(
                    len(x), device=x.device
                )[:, None] + len(old)
                keep = keep.repeat_interleave(32, 1)
                if valid is not None:
                    keep = keep & valid.flatten()[None, :]
                key = self.memory(mem).flatten(0, 1)[None]
                x = x + self.cross(self.norm(x), key, mask=keep[:, None, None, :])
        elif history is not None and len(history):
            x = x + self.cross(self.norm(x), self.memory(history).flatten(0, 1)[None])
        output = self.read(x + self.ff(self.norm(x)))
        if self.local is not None:
            output = output + self.local(code.unflatten(-1, (32, -1)))
        return output


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.spatial = Attention(d, heads)
        self.temporal = Attention(d, heads)
        self.history = Attention(d, heads)
        self.ff = FF(d, d * 8 // 3)
        self.norms = nn.ModuleList(Norm(d) for _ in range(4))
        self.mod = nn.Linear(d, 8 * d)
        nn.init.normal_(self.mod.weight, std=0.01)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, cond, space, time, whole, memory):
        n, f, p, d = x.shape
        params = self.mod(F.silu(cond)).view(n, 4, 2, 1, 1, d)

        def ada(i):
            shift, scale = params[:, i].unbind(1)
            return self.norms[i](x) * (1 + scale) + shift

        x = x + self.spatial(ada(0).flatten(0, 1), phase=space).reshape_as(x)
        if f > 1:
            y = ada(1).transpose(1, 2).flatten(0, 1)
            x = x + self.temporal(y, phase=time).view(n, p, f, d).transpose(1, 2)
        if memory is not None:
            values, phase, mask = memory
            x = x + self.history(
                ada(2).flatten(1, 2), values, phase=whole, key_phase=phase, mask=mask
            ).reshape_as(x)
        return x + self.ff(ada(3))


class VelocityDiT(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.dit
        self.dim = 64 if d >= 64 else 8
        self.x = nn.Linear(256, d)
        self.memory = nn.Linear(256, d)
        self.semantic = nn.Sequential(Norm(c.width), nn.Linear(c.width, d))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer(
            "freq", 1000 * 10000.0 ** (-torch.arange(d // 2).float() * 2 / d)
        )
        self.blocks = nn.ModuleList(Block(d, d // self.dim) for _ in range(c.depth))
        self.out = nn.Sequential(Norm(d), nn.Linear(d, 256))

        self.layerwise_condition = c.layerwise_condition
        if self.layerwise_condition:
            # One GEMM for independent row slices. Construct after shared layers
            # so all common parameters start identically with the same seed.
            packed = nn.Linear(c.width, c.depth * d)
            with torch.no_grad():
                packed.weight[:d].copy_(self.semantic[1].weight)
                packed.bias[:d].copy_(self.semantic[1].bias)
            self.semantic[1] = packed

    def prepare(self, code, shape, history=(), targets=None):
        # One causal sequence, or a single independent row. History may have
        # different H,W,F. No target i can enter the memory for query i.
        n, f, h, w, _ = shape
        prefix = []
        positions = []
        until = []
        start = 0
        for ref in history:
            prefix.append(ref.reshape(-1, 256))
            positions.append(coords(ref, start).reshape(-1, 3))
            until.append(
                torch.zeros(len(prefix[-1]), device=code.device, dtype=torch.long)
            )
            start += len(ref) * ref.size(1)
        pos = coords(code.new_empty(1).expand(shape), start)
        if targets is not None and n > 1:
            prefix.append(targets[:-1].reshape(-1, 256))
            positions.append(pos[:-1].reshape(-1, 3))
            until.append(
                torch.arange(1, n, device=code.device).repeat_interleave(f * h * w)
            )
        memory = None
        if prefix:
            keep = (
                torch.cat(until)[None, :]
                <= torch.arange(n, device=code.device)[:, None]
            )
            memory = (
                self.memory(torch.cat(prefix))[None],
                rotor(torch.cat(positions)[None], self.dim),
                keep[:, None, None, :],
            )
        semantic = self.semantic(code)
        if self.layerwise_condition:
            semantic = semantic.unflatten(-1, (len(self.blocks), -1)).transpose(0, 1)
        return (
            semantic,
            rotor(pos.flatten(0, 1), self.dim),
            rotor(pos.transpose(1, 2).flatten(0, 1), self.dim) if f > 1 else None,
            rotor(pos.flatten(1, 2), self.dim),
            memory,
        )

    def forward(self, state, t, prepared):
        semantic, *context = prepared
        phase = t.float()[:, None] * self.freq
        cond = semantic + self.time(torch.cat((phase.cos(), phase.sin()), -1))
        x = self.x(state.flatten(2, 3))
        for i, block in enumerate(self.blocks):
            x = block(x, cond[i] if self.layerwise_condition else cond, *context)
        return self.out(x).reshape_as(state).float()


class OmniV2(nn.Module):
    def __init__(self, c=Config(), lm=None):
        super().__init__()
        self.config = c
        if c.native_codec and not c.normalized_reconstruction:
            raise ValueError("native_codec requires normalized_reconstruction")
        # Fixed throughout a step and at inference. No per-example side channel.
        if c.normalized_reconstruction:
            self.register_buffer("latent_power", torch.tensor([c.scale ** 2, 1.0]))
        self.visual = VisualCodec()
        self.audio = AudioCodec()
        self.reader = Compressor(c)
        self.sound = Sound(c)
        self.fuse = nn.Linear(c.width * 2, c.width, bias=not c.paired_audio)
        if c.paired_audio:
            nn.init.eye_(self.fuse.weight[:, c.width:])
        self.visual_norm = Norm(c.width)
        self.audio_norm = nn.Identity() if c.paired_audio else Norm(c.width)
        self.refine = None if c.paired_audio else nn.Sequential(Norm(c.width), FF(c.width, c.width))
        self.dit = VelocityDiT(c)
        if c.audio_dit:
            from .audio_dit import AudioDiT
            self.sound.flow = AudioDiT(c.width, c.audio)
        if lm is not None and lm.config.hidden_size != c.width:
            raise ValueError("Micro width must match the media token width")
        self.lm = lm

    @classmethod
    def with_micro(cls, checkpoint, c=Config()):
        from transformers import AutoModelForCausalLM
        from wispell.moe import register_moe

        register_moe()
        return cls(
            c, AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
        )

    def sequence(self, parts, cache=None, use_cache=False):
        """One stream. Parts are 1-D text IDs or [positions,width] media.
        Read output i for position i+1, never the observed token being predicted.
        """
        if self.lm is None:
            raise RuntimeError("Micro is not attached in reconstruction")
        emb = self.lm.get_input_embeddings()
        tokens = torch.cat(
            [emb(x) if x.ndim == 1 else x.to(emb.weight.dtype) for x in parts]
        )
        out = self.lm.model(
            inputs_embeds=tokens[None], past_key_values=cache, use_cache=use_cache
        )
        return out.last_hidden_state[0], out.past_key_values

    def text_logits(self, hidden):
        return self.lm.get_output_embeddings()(hidden)

    def visual_grid(self, pixels):
        return self._visual_grid(self.visual.encode(pixels))

    def _visual_grid(self, raw):
        scale = self.latent_power[0].sqrt() if self.config.normalized_reconstruction else self.config.scale
        return raw.float() / scale

    def audio_grid(self, wave):
        return self._audio_grid(self.audio.encode(wave))

    def _audio_grid(self, z):
        if self.config.normalized_reconstruction:
            z = z.float() / self.latent_power[1].sqrt()
        return z

    @torch.no_grad()
    def update_power(self, stats):
        """Global normalized sums of squares and element counts, excluding history."""
        if not self.training or not self.config.normalized_reconstruction:
            return
        energy, count = stats.unbind(1)
        # Recover raw power from grids normalized with the previous step's EMA.
        observed = self.latent_power * (energy / count.clamp_min(1))
        updated = self.latent_power.lerp(observed, 0.02).clamp_min(1e-8)
        self.latent_power.copy_(torch.where((count > 0) & (energy > 0), updated, self.latent_power))

    def encode(self, pixels=None, wave=None, valid=None, *, return_native=False):
        if pixels is None and wave is None:
            raise ValueError("Missing media")
        z = a = code = raw_visual = raw_audio = None
        if pixels is not None:
            if pixels.ndim != 5 or pixels.size(1) not in (1, 4):
                raise ValueError("Expected 1 or 4 frames")
            raw_visual = self.visual.encode(pixels)
            z = self._visual_grid(raw_visual)
            code = self.reader(z)
        if wave is not None:
            if valid is not None:
                wave = wave.masked_fill(~valid, 0.0)
            raw_audio = self.audio.encode(wave)
            a = self._audio_grid(raw_audio)
            ac = self.sound.condition(a)
            if code is None:
                code = self.sound.pack(ac, a)
            else:
                if len(ac) != len(code):
                    raise ValueError("Unaligned audiovisual blocks")
                both = self.fuse(
                    torch.cat((self.visual_norm(code), self.audio_norm(ac)), -1)
                )
                if self.refine is not None:
                    both = self.sound.pack(both + self.refine(both), a)
                code = (
                    both
                    if valid is None
                    else torch.where(
                        valid.reshape(len(code), -1).any(-1, keepdim=True), both, code
                    )
                )
        if return_native:
            return code, z, a, raw_visual, raw_audio
        return code, z, a

    def decode_audio(self, z):
        if self.config.native_codec:
            z = z.float() * self.latent_power[1].sqrt()
        return self.audio.decode(z)

    def decode(self, z, size):
        if self.config.native_codec:
            return self.visual.decode(z.float() * self.latent_power[0].sqrt(), size)
        if self.config.normalized_reconstruction:
            return self.visual.decode(z, size)
        return self.visual.decode(z * self.config.scale, size)

    @staticmethod
    def sample_time(z, one_jump):
        uniform = torch.rand(len(z), device=z.device)
        return ((uniform - 0.25) / 0.75).clamp_min(0) if one_jump else uniform

    def flow(self, code, z, history=(), *, t=None, noise=None, one_jump=False):
        # Stop only the velocity labels and the interpolation target.
        goal = z.detach()
        if noise is None:
            noise = torch.randn_like(goal)
        if t is None:
            t = self.sample_time(goal, one_jump)
        u = t[:, None, None, None, None]
        prepared = self.dit.prepare(code, z.shape, history, z)
        if one_jump:
            # Reuse the differentiable condition. Never cache no-grad casts
            # of DiT parameters for the second (trainable) call.
            with (
                torch.no_grad(),
                torch.autocast(
                    z.device.type,
                    enabled=torch.is_autocast_enabled()
                    if z.is_cuda
                    else torch.is_autocast_cpu_enabled(),
                    dtype=torch.get_autocast_gpu_dtype()
                    if z.is_cuda
                    else torch.get_autocast_cpu_dtype(),
                    cache_enabled=False,
                ),
            ):
                initial = self.dit(noise, torch.zeros_like(t), prepared)
                state = noise + u * initial
            velocity = self.dit(state, t, prepared)
            endpoint = state + (1 - u) * velocity
            if self.config.normalized_reconstruction:
                return F.mse_loss(endpoint.float(), goal.float()), endpoint
            # Legacy velocity objective for existing checkpoints.
            error = (endpoint - goal) / (1 - u).clamp_min(1 / 16)
            return error.square().mean(), endpoint
        state = torch.lerp(noise, goal, u)
        velocity = self.dit(state, t, prepared)
        error = (velocity - (goal - noise)).square()
        return error.mean(), state + (1 - u) * velocity

    @torch.no_grad()
    def sample(
        self, code, size, frames, steps=2, history=(), *, noise=None, targets=None
    ):
        """targets is only for parallel teacher-history evaluation of consecutive blocks."""
        if frames not in (1, 4) or steps < 1:
            raise ValueError("Invalid sampling spec")
        h, w = size
        shape = (len(code), frames, (h + 15) // 16, (w + 15) // 16, 256)
        if noise is None:
            noise = torch.randn(shape, device=code.device)
        if noise.shape != shape:
            raise ValueError("Wrong noise grid")
        prepared = self.dit.prepare(code, shape, history, targets)
        state = noise.float()
        for i in range(steps):
            t = state.new_full((len(code),), i / steps)
            state = state + self.dit(state, t, prepared) / steps
        return state, self.decode(state, size)
