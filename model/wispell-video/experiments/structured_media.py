"""Opt-in observed-media experiment. No extra target information outside the token."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from temporal_media import TemporalAVReconstructor, ObservedTimeTrunk
from spectral_packet import SpectralSound


AV_AUDIO = 1536
AV_VIDEO = 2048 - AV_AUDIO


def spatial_basis():
    # Orthonormal 16x16 cosine filters. Sort luminance and opponent channels
    # by frequency so truncating a prefix retains low spatial frequencies.
    freq = torch.arange(16).float()
    d = torch.cos(math.pi / 16 * freq[:, None] * (freq + 0.5))
    d = F.normalize(d, dim=1)
    colors = F.normalize(
        torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0], [1.0, 1.0, -2.0]]), dim=1
    )
    cost = (freq[:, None] ** 2 + freq[None, :] ** 2)[None] * torch.tensor(
        [1.0, 4.0, 4.0]
    )[:, None, None]
    ix = cost.flatten().argsort(stable=True)[:256]
    return torch.einsum("ac,ih,jw->aijchw", colors, d, d).flatten(0, 2)[ix]


def fit(x, n):
    return F.pad(x[..., :n], (0, max(0, n - x.shape[-1])))


def layout(h, w):
    # Keep the whole field of view in the prefix allotted to a joint block.
    scale = min(1.0, math.sqrt(((AV_VIDEO - 1) // 3) / (h * w)))
    return max(1, int(h * scale)), max(1, int(w * scale))


def dense(z, width):
    h, w = z.shape[1:3]
    planes = z.permute(0, 3, 1, 2)
    if layout(h, w) != (h, w):
        planes = F.adaptive_avg_pool2d(planes, layout(h, w))
    return fit(planes.flatten(1), width)


def restore(t, h, w):
    a, b = layout(h, w)
    planes = fit(t, 256 * a * b).reshape(len(t), 256, a, b)
    if (a, b) != (h, w):
        planes = F.interpolate(
            planes, size=(h, w), mode="bilinear", align_corners=False
        )
    return planes.permute(0, 2, 3, 1)


def motion(z, prev):
    # Prioritize locations, then low-frequency components across all four frames.
    b, h, w, _ = z.shape
    d = (z - prev).unflatten(-1, (4, 256)).permute(0, 3, 1, 2, 4).flatten(2, 3)
    idx = d.square().sum(-1).topk(4).indices.sort(-1).values
    # Two explicit coordinates per selected cell. No out-of-band indices.
    mask = torch.stack((idx // w, idx % w), -1).float()
    mask = 2 * (mask + 0.5) / mask.new_tensor([h, w]) - 1
    vals = d.gather(2, idx[..., None].expand(-1, -1, -1, 256))
    return torch.cat((mask.flatten(1), vals.permute(0, 3, 1, 2).flatten(1)), 1)


def restore_motion(t, prev):
    b, h, w, _ = prev.shape
    count = 32
    xy = ((t[:, :count].reshape(b, 4, 4, 2) + 1) * 0.5 * t.new_tensor([h, w])).long()
    idx = xy[..., 0].clamp(0, h - 1) * w + xy[..., 1].clamp(0, w - 1)
    values = fit(t[:, count:], 4096).reshape(b, 256, 4, 4).permute(0, 2, 3, 1)
    delta = t.new_zeros(b, 4, h * w, 256).scatter_add_(
        2, idx[..., None].expand_as(values), values
    )
    return prev + delta.transpose(1, 2).reshape_as(prev)


class ResidualOutput(nn.Module):
    def forward(self, raw, state, t, initial_noise):
        return raw.float()


class StructuredField(nn.Module):
    def __init__(self, head, aligned):
        super().__init__()
        self.aligned = aligned
        self.core = head
        self.core.seed_velocity = ResidualOutput()
        nn.init.zeros_(self.core.output[-1].weight)
        nn.init.zeros_(self.core.output[-1].bias)

    @property
    def memory(self):
        return self.core.memory

    def prepare_image(self, hidden, height, width, reference_grids=()):
        return (
            self.core.prepare_image(hidden, height, width, reference_grids),
            restore(hidden, height, width),
        )

    def prepare(self, hidden, history, *, memory=None):
        prev = history[-1][..., -256:].repeat(1, 1, 1, 4).float()
        h, w = prev.shape[1:3]
        token = hidden[:, 1:].float()
        base = restore(token, h, w).repeat(1, 1, 1, 4)
        if 4 <= h * w <= 144:
            base = torch.where(
                (hidden[:, 0] < 0)[:, None, None, None],
                base,
                restore_motion(token, prev),
            )
        return self.core.prepare(hidden, history, memory=memory), base

    def forward(self, prepared, state, t, noise):
        cond, base = prepared
        # Present the current endpoint estimate to the residual model. At
        # t=0 this is the decoded token, without the random carrier. At t>0
        # this also contains the integral of all preceding learned updates.
        if self.aligned:
            state = state + (1 - t[:, None, None, None]) * (base - noise)
        velocity = self.core(cond, state, t, noise).float()
        return base - noise + 0.05 * velocity


class ResidualTrunk(ObservedTimeTrunk):
    def forward_cached(self, observed, modality, cache, offset, *, trace=None):
        h, kv = super().forward_cached(observed, modality, cache, offset, trace=trace)
        gain = torch.where((modality >= 2)[:, None], 0.0002, 0.01)
        return observed + gain * (h - observed), kv


class AVAdapter(nn.Module):
    """Initialize two disjoint prefixes, then allow learned dense cross-modal corrections."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(4096, 2048, bias=False)
        self.picture_delta = nn.Linear(2048, 2048, bias=False)
        self.audio_delta = nn.Linear(2048, AV_AUDIO, bias=False)
        for m in self.children():
            nn.init.zeros_(m.weight)

    def forward(self, visual, audio):
        joint = torch.cat((visual[:, :AV_VIDEO], audio), -1)
        with torch.autocast(joint.device.type, enabled=False):
            return joint + 0.0001 * self.encode(
                torch.cat((visual, fit(audio, 2048)), 1)
            )

    def picture(self, h):
        return fit(h[:, :AV_VIDEO], 2048) + 0.001 * self.picture_delta(h)

    def sound(self, h):
        return h[:, AV_VIDEO:] + 0.0001 * self.audio_delta(h)


class StructuredReconstructor(TemporalAVReconstructor):
    def __init__(self, *, attention_residuals=True, aligned=False):
        super().__init__(attention_residuals=attention_residuals)
        self.trunk = ResidualTrunk(attention_residuals=attention_residuals)
        self.sound = SpectralSound()
        self.fusion = AVAdapter()
        v = self.visual
        with torch.no_grad():
            basis = spatial_basis()
            v.analysis.copy_(basis * 0.125)
            v.synthesis.copy_(basis * 8)
        del v.condition
        v.head = StructuredField(v.head, aligned)
        v.train_one_jump = True
        v.min_remaining = 0.5

    def observed(self, kind, x, wave, valid):
        if kind == "music":
            return super().observed(kind, x, wave, valid)
        if kind == "image":
            token = dense(self.visual.encode_target_grid(x).float(), 2048)
            return token, token.new_zeros(len(token), dtype=torch.long)
        z = self.visual.encode(x[1:]).float()
        prev = self.visual.encode(x[:, -1:][:-1]).float().repeat(1, 1, 1, 4)
        b, h, w, _ = z.shape
        picture = dense(z.unflatten(-1, (4, 256)).mean(-2), 2047)
        first = torch.ones((b, 1), dtype=torch.bool, device=z.device)
        if 4 <= h * w <= 144:
            first = ~x[:-1].flatten(1).any(1, keepdim=True).bool()
            picture = torch.where(first, picture, fit(motion(z, prev), 2047))
        token = torch.cat((1.0 - 2.0 * first.float(), picture), -1)
        present = valid.reshape(b, -1).any(-1)
        if present.any():
            audio = self.sound.encode_blocks(wave.masked_fill(~valid, 0), AV_AUDIO)[0]
            token = torch.where(present[:, None], self.fusion(token, audio), token)
        return token, 1 + present.long()


def from_config(config):
    version = config["structured_media"]
    if version == "learned-av-v1":
        from learned_media import LearnedMedia

        return LearnedMedia(
            attention_residuals=config.get("attention_residuals", False)
        )
    if version not in ("spatial-spectral-v2", "spatial-spectral-v3"):
        raise ValueError(f"Unsupported experimental media layout: {version!r}")
    return StructuredReconstructor(
        attention_residuals=config.get("attention_residuals", False),
        aligned=version == "spatial-spectral-v3",
    )
