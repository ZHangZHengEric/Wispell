"""Blockwise latent audio flow. History is local to a single conversation."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .omni_v2 import Attention, FF, Norm


def phase(position, dim):
    freq = 10000.0 ** (-torch.arange(dim // 2, device=position.device).float() * (2 / dim))
    angle = position[:, None] * freq
    return angle.cos()[None, None], angle.sin()[None, None]


class DenoiserLayer(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.condition = nn.Linear(width, d)
        self.modulate = nn.Sequential(nn.SiLU(), nn.Linear(d, 4*d))
        self.attn = Attention(d, 8)
        self.ff = FF(d, 3*d)
        self.norm1 = Norm(d)
        self.norm2 = Norm(d)

    def forward(self, x, code, time):
        a, b, c, d = self.modulate(self.condition(code) + time).unsqueeze(1).chunk(4, -1)
        x = x + self.attn(self.norm1(x) * (1 + a) + b)
        return x + self.ff(self.norm2(x) * (1 + c) + d)


class AudioDiT(nn.Module):
    """Reuse the pretrained Sound as the first block, then refine its 32 slots."""
    def __init__(self, width, d, depth=6, channels=64):
        super().__init__()
        self.input_proj = nn.Linear(channels, d)
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.layers = nn.ModuleList(DenoiserLayer(d, width) for _ in range(depth-1))
        self.final = Norm(d)
        self.register_buffer("freq", 1000 * 10000.0 ** (-torch.arange(d//2).float() * (2/d)))

    def forward(self, sound, h, state, t, past, current, valid=None):
        # One query block per example. Only the cross-attention spans blocks.
        theta = t[:, None].float() * self.freq
        time = self.time(torch.cat((theta.cos(), theta.sin()), -1))
        x = sound.out(h).unflatten(-1, (32, -1)) + sound.pos
        x = x + self.input_proj(state) + time[:, None]
        x = x + sound.self_attn(sound.norm(x))
        # Per-slot RoPE. Relative distance 1 joins the preceding block's
        # last slot to this block's first. No current or future clean K/V.
        mem = torch.cat((past, current[:-1]))
        if len(mem):
            q = torch.arange(len(x)*32, device=x.device) + len(past)*32
            k = torch.arange(len(mem)*32, device=x.device)
            distance = (q // 32)[:, None] - (k // 32)[None, :]
            keep = (distance > 0) & (distance <= 128)
            if valid is not None:
                keep = keep & valid.flatten()[None, :]
            dim = x.size(-1) // sound.cross.heads
            cross = sound.cross(sound.norm(x).flatten(0, 1)[None],
                                sound.memory(mem).flatten(0, 1)[None],
                                phase=phase(q, dim), key_phase=phase(k, dim),
                                mask=keep[None, None])
            x = x + cross.reshape_as(x)
        x = x + sound.ff(sound.norm(x))
        for layer in self.layers:
            x = layer(x, h, time)
        return sound.read(self.final(x)).float()


def velocity(sound, h, state, t, history, *, past=None, slots=None):
    """Predict one velocity per block, in parallel given observed clean history."""
    # slots covers past followed by history, including the last query block.
    offset = 0 if past is None else len(past)
    memory = history if past is None else torch.cat((past, history))
    out = []
    for i in range(0, len(h), 32):
        tile = slice(i, i+32)
        start = offset + i
        lo = max(0, start - 128)
        hi = min(start + 32, len(memory))
        mask = None if slots is None else slots[lo:hi-1]
        args = (sound, h[tile], state[tile], t[tile], memory[lo:start], history[tile], mask)
        if len(h) > 256 and torch.is_grad_enabled():
            out.append(checkpoint(sound.flow, *args, use_reentrant=False))
        else:
            out.append(sound.flow(*args))
    return torch.cat(out)


@torch.no_grad()
def sample_next(sound, h, past, noise, steps=8):
    """One generated block. Caller feeds it back into the LM and history."""
    state = noise.float()
    for i in range(steps):
        t = state.new_full((1,), i/steps)
        state = state + sound.flow(sound, h, state, t, past[-128:], past[:0]) / steps
    return state


def reconstruction_flow(sound, code, z, past, valid, slots, times, noise, valid_count):
    """Velocity MSE normalized across the global batch by real audio samples."""
    goal = z.detach().float()
    past = None if past is None else past.detach()
    weights = valid.reshape(len(z), 32, 125).float().sum(-1)
    loss = goal.new_zeros(())
    estimate = None
    for t, eps in zip(times, noise, strict=True):
        u = t[:, None, None]
        state = eps.lerp(goal, u)
        v = velocity(sound, code, state, t, goal, past=past, slots=slots)
        error = (v - (goal - eps)).square().mean(-1)
        loss = loss + (error * weights).sum()
        if estimate is None:
            estimate = state + (1 - u) * v.detach()
    return loss / (len(times) * max(1, valid_count)), estimate


@torch.no_grad()
def sample_reconstruction(sound, code, z, past, slots, noise, steps=8):
    """From noise, with real previous blocks and the current compressed condition."""
    if steps < 1:
        raise ValueError("Need at least one step")
    state = noise.float()
    for i in range(steps):
        t = state.new_full((len(state),), i / steps)
        state = state + velocity(sound, code, state, t, z, past=past, slots=slots) / steps
    return state
