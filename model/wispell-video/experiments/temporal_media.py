"""Causal, same-position reconstruction of observed mixed media."""

import torch
from torch import nn

from wispell_video.attention_residuals import AttentionResiduals
from wispell_video.model import Config, Layer, SAMPLES
from still_and_sound import JointAVReconstructor


class ObservedTimeTrunk(nn.Module):
    """The Wispell rotary MoE layer, with a shallow stack for small-set diagnostics."""

    def __init__(self, residual_scale=None, *, attention_residuals=False):
        super().__init__()
        cfg = Config(
            width=2048, heads=32, kv_heads=8, experts=4, top_k=2, expert_width=128
        )
        self.layers = nn.ModuleList((Layer(cfg, window=4), Layer(cfg)))
        self.modality = nn.Embedding(4, cfg.width)
        nn.init.normal_(self.modality.weight, std=0.01)
        if attention_residuals and residual_scale is not None:
            raise ValueError(
                "choose either attention residuals or scalar residual scaling"
            )
        self.depth_reads = (
            AttentionResiduals(cfg.width, len(self.layers))
            if attention_residuals
            else None
        )
        self.scale = (
            None
            if residual_scale is None
            else nn.Parameter(torch.full((len(self.layers),), residual_scale))
        )
        self.norm = nn.RMSNorm(cfg.width)
        dim = cfg.width // cfg.heads
        self.register_buffer(
            "inverse_freq", 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)
        )

    def forward(self, observed, modality, *, trace=None):
        hidden, _ = self.forward_cached(observed, modality, None, 0, trace=trace)
        return hidden

    def forward_cached(self, observed, modality, cache, offset, *, trace=None):
        size = observed.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        x = (observed / size + self.modality(modality))[None]
        angle = (
            torch.arange(offset, offset + len(observed), device=x.device)[:, None] * self.inverse_freq
        )
        rotary = angle.cos(), angle.sin()
        if self.depth_reads is not None:
            x, updated = self.depth_reads(x, self.layers, rotary, cache, trace=trace)
            return self.norm(x[0]) * size, updated
        updated = []
        for index, layer in enumerate(self.layers):
            after, kv = layer(x, None if cache is None else cache[index], rotary=rotary)
            updated.append(kv)
            x = after if self.scale is None else x + self.scale[index] * (after - x)
        return self.norm(x[0]) * size, updated


class TemporalAVReconstructor(JointAVReconstructor):
    def __init__(self, residual_scale=None, *, attention_residuals=False):
        super().__init__("patch", "dense")
        self.trunk = ObservedTimeTrunk(
            residual_scale, attention_residuals=attention_residuals
        )

    def observed(self, kind, x, wave, valid):
        if kind == "image":
            token = self.visual.encode_image_condition(x)
            return token, token.new_zeros(len(token), dtype=torch.long)
        if kind == "music":
            token = self.sound.encode_condition(wave)[0]
            return token, token.new_full((len(token),), 3, dtype=torch.long)
        visual = self.visual.condition(x[:-1], x[1:])
        has_audio = valid.reshape(len(visual), SAMPLES).any(-1)
        if has_audio.any():
            audio = self.sound.encode_condition(wave.masked_fill(~valid, 0))[0]
            joint = self.fusion.encode(torch.cat((visual, audio), dim=-1))
            visual = torch.where(has_audio[:, None], joint, visual)
        return visual, 1 + has_audio.long()

    def reconstruct_image(self, x, *, block_condition=None, **kwargs):
        if block_condition is None:
            block_condition = self.trunk(*self.observed("image", x, None, None))
        return self.visual.reconstruct_image(
            x, block_condition=block_condition, **kwargs
        )

    def reconstruct_music(self, wave, *, block_condition=None):
        if block_condition is None:
            block_condition = self.trunk(*self.observed("music", None, wave, None))
        return self.sound.decode_blocks(block_condition[None]), (None, None)

    def forward(
        self,
        clip,
        waveform,
        valid,
        seed,
        *,
        sample=False,
        block_condition=None,
        return_audio_codes=False,
        spatial_prefix=None,
    ):
        if block_condition is None:
            block_condition = self.trunk(*self.observed("video", clip, waveform, valid))
        sound = codes = None
        visual = block_condition
        present = valid.reshape(len(visual), SAMPLES).any(-1, keepdim=True)
        if present.any():
            visual = torch.where(present, self.fusion.picture(visual), visual)
            codes = self.fusion.sound(block_condition)[None]
            sound = self.sound.decode_blocks(codes)
            if hasattr(self, "wave_head"):
                sound = self.wave_head(sound)
            if getattr(self, "match_sound", False):
                from consistent_sound import match_slots

                sound = match_slots(sound, codes, self.sound.analysis.weight)
        if getattr(self.visual.head, "full_condition", False):
            visual = (visual, block_condition)
            if hasattr(self.visual.head, "av_writer"):
                visual += (present,)
        prev = clip[:-1]
        history, offset = self.visual_history(prev, spatial_prefix)
        loss_or_codec, pred = self.visual(
            prev,
            clip[1:],
            history,
            offset,
            seed,
            sample=sample,
            block_condition=visual,
        )
        if return_audio_codes:
            return loss_or_codec, pred, sound, codes
        return loss_or_codec, pred, sound
