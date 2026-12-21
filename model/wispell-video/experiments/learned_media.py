"""Observed-media baseline. No coordinate or scalar quota for either modality."""

import torch
from torch import nn
from temporal_media import TemporalAVReconstructor, ObservedTimeTrunk
from structured_media import StructuredField, spatial_basis, dense, restore


class JointCode(nn.Module):
    def __init__(self, width=2048):
        super().__init__()
        self.encode = nn.Linear(2 * width, width, bias=False)
        self.picture = nn.Linear(width, width, bias=False)
        self.sound = nn.Linear(width, width, bias=False)
        # Tied transpose only at initialization. Readers then learn independently.
        with torch.no_grad():
            nn.init.orthogonal_(self.encode.weight)
            v, a = self.encode.weight.chunk(2, 1)
            self.picture.weight.copy_(v.T)
            self.sound.weight.copy_(a.T)

    def forward(self, v, a):
        return self.encode(torch.cat((v, a), -1))


class FrameField(StructuredField):
    def __init__(self, head):
        super().__init__(head, True)
        self.expand = nn.Linear(256, 1024, bias=False)
        with torch.no_grad():
            self.expand.weight.mul_(0.01).add_(torch.eye(256).repeat(4, 1))

    def prepare(self, hidden, history, *, memory=None):
        prev = history[-1][..., -256:].float()
        h, w = prev.shape[1:3]
        # Raw blank history is encoded as black. Avoid a second validity bit
        # or any separate channel from the current target.
        picture = self.expand(restore(hidden.float(), h, w)).float() + prev.repeat(
            1, 1, 1, 4
        )
        return self.core.prepare(hidden, history, memory=memory), picture


class AdaptiveTrunk(ObservedTimeTrunk):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gate = nn.Linear(2048, 2048)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward_cached(self, observed, modality, cache, offset, *, trace=None):
        h, kv = super().forward_cached(observed, modality, cache, offset, trace=trace)
        weight = torch.sigmoid(self.gate(observed))
        return observed + weight * (h - observed), kv


class LearnedMedia(TemporalAVReconstructor):
    field_type = FrameField

    def __init__(self, *, attention_residuals=True):
        super().__init__(attention_residuals=attention_residuals)
        self.trunk = AdaptiveTrunk(attention_residuals=attention_residuals)
        self.fusion = JointCode()
        v = self.visual
        # Random orthogonal rotations among nearby frequency channels.
        # No data-dependent fit, no weights taken from another run.
        with torch.no_grad():
            rotation = torch.linalg.qr(torch.randn(64, 4, 4)).Q
            basis = (rotation @ spatial_basis().reshape(64, 4, -1)).reshape_as(
                v.analysis
            )
            v.analysis.copy_(basis * 0.125)
            v.synthesis.copy_(basis * 8)
            nn.init.orthogonal_(self.sound.analysis.weight)
            self.sound.synthesis.weight.copy_(self.sound.analysis.weight.T)
        del v.condition
        self.compress = nn.Linear(1024, 256, bias=False)
        with torch.no_grad():
            self.compress.weight.mul_(0.01).add_(torch.eye(256).repeat(1, 4) / 4)
        v.head = self.field_type(v.head)
        v.train_one_jump = True
        v.min_remaining = 0.5

    def observed(self, kind, x, wave, valid):
        if kind == "music":
            return super().observed(kind, x, wave, valid)
        if kind == "image":
            code = dense(self.visual.encode_target_grid(x).float(), 2048)
            return code, code.new_zeros(len(code), dtype=torch.long)
        z = self.visual.encode(x[1:])
        prev = self.visual.encode(x[:-1, -1:]).repeat(1, 1, 1, 4)
        code = dense(self.compress(z - prev).float(), 2048)
        present = valid.reshape(len(code), -1).any(-1)
        if present.any():
            audio = self.sound.encode_blocks(wave.masked_fill(~valid, 0))[0]
            joint = self.fusion(code, audio)
            code = torch.where(present[:, None], joint, code)
        return code, 1 + present.long()
