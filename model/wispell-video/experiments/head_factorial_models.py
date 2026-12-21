"""Paired velocity fields for the observed-block CNN / dense DiT comparison."""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from wispell_video.model import (
    Config,
    FlowVisualHead,
    SeedVelocityField,
    SpatialHistoryAttention,
    SpatialMemoryRead,
    SpatialMemory,
)


def planes(grid):
    b, h, w, channels = grid.shape
    frames = channels // 256
    return (
        grid.reshape(b, h, w, frames, 256).permute(0, 3, 4, 1, 2).reshape(b * frames, 256, h, w)
    )


def grid(planes, frames=4):
    _, _, h, w = planes.shape
    return (
        planes.reshape(-1, frames, 256, h, w).permute(0, 3, 4, 1, 2).reshape(-1, h, w, frames * 256)
    )


class CNNField(nn.Module):
    def __init__(self):
        super().__init__()
        config = replace(
            Config.flow_video(cnn_spatial_layer=12), flow_frame_deltas=True
        )
        self.flow = FlowVisualHead(config)
        self.flow.known_image.requires_grad_(False)  # video continuation only

    def prepare(self, hidden, history):
        h, w = history[-1].shape[1:3]
        mem = self.flow.condition.spatial_attention.prepare(history, video_start=0)
        context = self.flow.context(
            hidden, (h, w), None, previous=history[-1], spatial_memory=mem
        )
        return context, mem, self.flow.frame_differences(hidden, (h, w))

    def forward(self, prepared, state, t, noise):
        context, mem, delta = prepared
        raw = self.flow(context, state, t, spatial_memory=mem, frame_differences=delta)
        return self.flow.seed_velocity(raw, state, t, noise)


@dataclass
class ImageReferenceMemory:
    spatial: SpatialMemory
    temporal: torch.Tensor  # B, H, W, preceding images, D


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = d // 64
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, *, last_only=False, bias=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, 64).permute(2, 0, 3, 1, 4)
        if last_only:
            q = q[:, :, -1:]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).reshape(b, q.size(2), d))


class DiTBlock(nn.Module):
    def __init__(self, d, ffn_width, read):
        super().__init__()
        self.space = Attention(d)
        self.time = Attention(d) if read else None
        self.history = SpatialMemoryRead(d) if read else None
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_width),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_width, d),
        )
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.zeros(2, d))

    def forward(self, x, condition, memory, *, spatial_bias=None, evidence=None, feedback=None):
        b, f, h, w, d = x.shape
        shift, scale = (condition + self.modulation).unbind(1)
        y = self.norm(x) * (1 + scale[:, None, None, None]) + shift[:, None, None, None]
        spatial = y.reshape(b * f, h * w, d)
        if spatial_bias is None:
            update = self.space(spatial)
        else:
            update = self.space(spatial, bias=spatial_bias)
        x = x + update.reshape_as(x)
        if self.time is not None and (f > 1 or isinstance(memory, ImageReferenceMemory)):
            y = self.norm(x).permute(0, 2, 3, 1, 4).reshape(b * h * w, f, d)
            if isinstance(memory, ImageReferenceMemory):
                prefix = self.norm(memory.temporal.reshape(b * h * w, -1, d))
                y = self.time(torch.cat((prefix, y), dim=1), last_only=True)
                memory = memory.spatial
            else:
                y = self.time(y)
            x = x + y.reshape(b, h, w, f, d).permute(0, 3, 1, 2, 4)
            queries = self.norm(x).reshape(b, f * h, w, d)
            if isinstance(memory, list):
                read = torch.cat(
                    [
                        self.history(q, m)
                        for q, m in zip(queries.split(1), memory, strict=True)
                    ]
                )
            else:
                read = self.history(queries, memory)
            x = x + read.reshape_as(x)
        hidden = self.norm(x)
        if evidence is not None:
            # Occupancy and magnitudes only enter through this block's FFN.
            hidden = hidden + self.evidence(evidence, f)[:, None]
        if feedback is not None:
            hidden = hidden + self.feedback(feedback)
        return x + self.ffn(hidden)


class GatedStateVelocity(SeedVelocityField):
    """Release some state damping while preserving the coefficient on known seed noise."""

    def __init__(self, channels, *, use_initial_noise=True):
        super().__init__(channels)
        self.release = nn.Parameter(torch.zeros(8, channels))
        self.use_initial_noise = use_initial_noise

    def forward(self, raw, state, t, initial_noise):
        # Both seed-dependent terms receive this value. Keep the state gate intact.
        if not self.use_initial_noise:
            initial_noise = state.new_zeros(())
        gate = self.interpolate(self.release[:, :state.shape[-1]], 8 * t.float()).clamp(0, 1)
        known_noise = (1 - t.float()[:, None, None, None]) * initial_noise.float()
        gated_state = state.float() + gate[:, None, None] * (
            known_noise - state.float()
        )
        return super().forward(raw, gated_state, t, initial_noise)


class NativeHistoryDetail(nn.Module):
    """Give each frame and fine cell a learnable path to the previous frame's texture."""

    def __init__(self, basis):
        super().__init__()
        self.register_buffer("constant", torch.linalg.qr(basis.float().sum((2, 3))).Q)
        self.gate = nn.Conv2d(160, 1, 3, padding=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, velocity, state, t, previous, features):
        gate = self.gate(features).float().clamp(0, 1)
        remaining = 1 - t.float()[:, None, None, None]
        endpoint = state.float() + remaining * velocity
        with torch.autocast(velocity.device.type, enabled=False):
            diff = (previous.float() - planes(endpoint)).permute(0, 2, 3, 1)
            detail = diff - (diff @ self.constant) @ self.constant.T
        # A bounded velocity correction; later solver stages naturally take smaller steps.
        return velocity + grid(gate * detail.permute(0, 3, 1, 2))


class RawConditionReadout(nn.Module):
    """Read the unchanged trunk vector at each native cell, with frame-specific weights."""

    def __init__(self):
        super().__init__()
        self.local_weights = nn.Conv2d(160 + 256, 2048, 1)
        self.readout = nn.Parameter(torch.zeros(4, 256, 2048))

    def forward(self, hidden, features, previous, state, velocity, t):
        b = len(hidden)
        h, w = features.shape[-2:]
        remaining = 1 - t.float()[:, None, None, None]
        # The existing endpoint is the common starting prediction. Learn an additive
        # update to its residual relative to the last real frame, in velocity units.
        previous_relative = planes(state.float() + remaining * velocity) - previous
        local = self.local_weights(torch.cat((features, previous_relative), 1))
        # delta[b,f,c,y,x] = sum_d W[f,c,d] * local[b,f,d,y,x] * hidden[b,d].
        # The block vector goes straight into this final contraction, in its original
        # coordinates. No learned preprocessing or intermediate code on that path.
        frames = state.shape[-1] // 256
        weights = self.readout[None, :frames] * hidden[:, None, None, :]
        correction = torch.bmm(weights.flatten(0, 1), local.flatten(2))
        return velocity + grid(correction.reshape(b * frames, 256, h, w), frames).float()


class DiTField(nn.Module):
    def __init__(
        self, ffn_width, d=768, depth=12, readout="bilinear", gate_state=False
    ):
        super().__init__()
        self.memory = SpatialHistoryAttention(1024)
        self.memory.query.requires_grad_(False)
        self.memory.output.requires_grad_(False)
        self.patch = nn.Conv2d(256, d, 2, stride=2)
        self.native_history_detail = None
        self.raw_condition_readout = None
        self.global_code = nn.Linear(2048, d)
        self.frame_code = nn.Linear(2048, 4 * 6 * 8 * 12)
        self.layout = nn.Conv2d(12, d, 1)
        self.past = nn.Conv2d(256, d, 2, stride=2)
        self.time = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.blocks = nn.ModuleList(
            DiTBlock(d, ffn_width, i % 4 == 3) for i in range(depth)
        )
        self.phase = nn.Parameter(torch.empty(4, d))
        nn.init.normal_(self.phase, std=0.02)
        self.fine = nn.Conv2d(d, 160, 1)
        self.fine_input = nn.Conv2d(512, 160, 1)
        self.output = nn.Sequential(
            nn.GroupNorm(16, 160),
            nn.SiLU(),
            nn.Conv2d(160, 160, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(160, 256, 1),
        )
        self.seed_velocity = (
            GatedStateVelocity(1024) if gate_state else SeedVelocityField(1024)
        )
        if readout not in ("bilinear", "subpixel", "direct_velocity"):
            raise ValueError(f"unknown DiT readout: {readout}")
        self.fine_phase = None
        if readout in ("subpixel", "direct_velocity"):
            # Start with the control's exact readout, then learn four independent
            # corrections per patch before the shared fine-grid neighbour convolution.
            self.fine_phase = nn.Conv2d(d, 4 * 160, 1)
            nn.init.zeros_(self.fine_phase.weight)
            nn.init.zeros_(self.fine_phase.bias)
        self.velocity_phase = None
        if readout == "direct_velocity":
            self.velocity_phase = nn.Conv2d(d, 4 * 256, 1)
            nn.init.zeros_(self.velocity_phase.weight)
            nn.init.zeros_(self.velocity_phase.bias)

    @staticmethod
    def expand_subcells(channels, height, width):
        cells = F.pixel_shuffle(channels, 2)
        pad_h, pad_w = height - cells.shape[-2], width - cells.shape[-1]
        if pad_h or pad_w:
            cells = F.pad(cells, (0, pad_w, 0, pad_h), mode="replicate")
        return cells

    def prepare(self, hidden, history, *, memory=None):
        b = len(hidden)
        h, w = history[-1].shape[1:3]
        last = planes(history[-1]).unflatten(0, (b, 4))[:, -1:]
        past = last.expand(-1, 4, -1, -1, -1).flatten(0, 1)
        memory = self.memory.prepare(history, video_start=0) if memory is None else memory
        return self._prepare_layout(hidden, past, memory, 4)

    def prepare_image(self, hidden, height, width, reference_grids=()):
        past = hidden.new_zeros(len(hidden), 256, height, width)
        memory = None
        if reference_grids:
            temporal = []
            for index, grid in enumerate(reference_grids):
                aligned = F.interpolate(grid.permute(0, 3, 1, 2), (height, width), mode="bilinear", align_corners=False)
                features = self.patch(aligned).permute(0, 2, 3, 1)
                freq = torch.arange(features.size(-1) // 2, device=features.device) * (-2 * math.log(10000) / features.size(-1))
                angle = (index - len(reference_grids)) * freq.exp()
                temporal.append(features + torch.cat((angle.sin(), angle.cos())).to(features.dtype))
            memory = ImageReferenceMemory(self.memory.prepare(reference_grids, single_frame=True), torch.stack(temporal, dim=3))
        return self._prepare_layout(hidden, past, memory, 1)

    def _prepare_layout(self, hidden, past, memory, frames):
        b = len(hidden)
        h, w = past.shape[-2:]
        packet = self.frame_code(hidden).reshape(b, 4, 12, 6, 8)[:, :frames].reshape(b * frames, 12, 6, 8)
        layout = self.layout(
            F.interpolate(
                packet, size=(h // 2, w // 2), mode="bilinear", align_corners=False
            )
        ) + self.past(past)
        d = layout.shape[1]
        # Absolute spatial positions permit attention to distinguish matching patches.
        inv = torch.exp(
            torch.arange(d // 4, device=layout.device) * (-math.log(10000) / (d // 4))
        )
        y = torch.arange(h // 2, device=layout.device)[:, None, None] * inv
        x = torch.arange(w // 2, device=layout.device)[None, :, None] * inv
        y, x = torch.broadcast_tensors(y, x)
        pos = torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), -1)
        position = (pos[None] + self.phase[:frames, None, None]).permute(0, 3, 1, 2)
        layout = (layout.unflatten(0, (b, frames)) + position.to(layout.dtype)).flatten(0, 1)
        prepared = (
            self.global_code(hidden),
            layout,
            past,
            memory,
        )
        if self.raw_condition_readout is not None:
            return (*prepared, hidden)
        return prepared

    def forward(self, prepared, state, t, noise):
        g, layout, past, memory = prepared[:4]
        fine = planes(state)
        frames = state.shape[-1] // 256
        x = (self.patch(fine) + layout).permute(0, 2, 3, 1).unflatten(0, (-1, frames))
        # Keep the feature axis contiguous throughout the residual stack. LayerNorm
        # otherwise repacks the convolution layout at each spatial and FFN sublayer.
        x = x.contiguous()
        cond = self.mod(g + self.time(t[:, None])).reshape(len(t), 2, -1)
        for block in self.blocks:
            x = block(x, cond, memory)
        coarse = x.flatten(0, 1).permute(0, 3, 1, 2)
        y = self.fine(coarse)
        y = F.interpolate(y, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        if self.fine_phase is not None:
            y = y + self.expand_subcells(self.fine_phase(coarse), *fine.shape[-2:])
        y = y + self.fine_input(torch.cat((past, fine), 1))
        velocity = self.seed_velocity(grid(self.output(y), frames), state, t, noise)
        if self.velocity_phase is not None:
            delta = self.expand_subcells(self.velocity_phase(coarse), *fine.shape[-2:])
            velocity = velocity + grid(delta, frames).float()
        if self.native_history_detail is not None:
            velocity = self.native_history_detail(velocity, state, t, past, y)
        if self.raw_condition_readout is not None:
            velocity = self.raw_condition_readout(
                prepared[4], y, past, state, velocity, t
            )
        return velocity


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def build(kind, readout="bilinear", gate_state=False):
    # Pick the nearest multiple of 64 for the dense FFN using exact parameter counts.
    with torch.device("meta"):
        target = count(CNNField())
        at64, at128 = count(DiTField(64)), count(DiTField(128))
    ffn = max(64, 64 * (1 + round((target - at64) / (at128 - at64))))
    if kind == "cnn" and (readout != "bilinear" or gate_state):
        raise ValueError(
            "alternate readout and state gate are only implemented for DiT"
        )
    model = (
        CNNField()
        if kind == "cnn"
        else DiTField(ffn, readout=readout, gate_state=gate_state)
    )
    if abs(count(model) / target - 1) > 0.015:
        raise ValueError("visual head parameter budgets differ")
    return model, ffn
