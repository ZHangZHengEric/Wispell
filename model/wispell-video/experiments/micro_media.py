"""Observed 4096-D media tokens through a private copy of a four-layer Micro."""

import torch
from torch import nn
from transformers import AutoModelForCausalLM, PretrainedConfig
from wispell.moe import register_moe
from conditional_media import ConditionalMedia, ConditionalField
from image_projection import Aligned
from spatial_media import RegionRead, RegionWrite


class MicroTrunk(nn.Module):
    scale = None

    def __init__(self, checkpoint):
        super().__init__()
        register_moe()
        if isinstance(checkpoint, PretrainedConfig):
            lm = AutoModelForCausalLM.from_config(
                checkpoint, dtype=torch.float32, attn_implementation="sdpa"
            )
        else:
            lm = AutoModelForCausalLM.from_pretrained(
                checkpoint,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
        cfg = lm.config
        if (
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.dense_prefix_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        ) != (4, 4096, 1, 32, 8):
            raise ValueError("Expected four-layer Q32 Micro")
        self.body = lm.model
        # Always pass inputs_embeds. No unused text vocabulary in the optimizer.
        self.body.embed_tokens = nn.Identity()
        self.modality = nn.Embedding(4, 4096)
        nn.init.normal_(self.modality.weight, std=0.01)
        self.gate = nn.Linear(4096, 4096)
        nn.init.constant_(self.gate.bias, -3.0)
        self.register_buffer(
            "input_rms", lm.lm_head.weight.detach().square().mean().sqrt().clone()
        )

    def forward(self, observed, modality, *, trace=None):
        return self.forward_cached(observed, modality, None, 0)[0]

    def forward_cached(self, observed, modality, cache, offset):
        if offset != (0 if cache is None else cache.get_seq_length()):
            raise ValueError("Unexpected history length")
        size = observed.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        x = (observed / size + self.modality(modality)) * self.input_rms
        out = self.body(
            inputs_embeds=x[None], past_key_values=cache, use_cache=not self.training
        )
        h = nn.functional.rms_norm(out.last_hidden_state[0].float(), (4096,)) * size
        return (
            observed + self.gate(observed).sigmoid() * (h - observed),
            out.past_key_values,
        )


class Joint4096(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(6144, 4096, bias=False)
        self.picture = nn.Linear(4096, 4096, bias=False)
        self.sound = nn.Linear(4096, 2048, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.encode.weight)
            self.picture.weight.copy_(self.encode.weight[:, :4096].T)
            self.sound.weight.copy_(self.encode.weight[:, 4096:].T)

    def forward(self, visual, audio):
        return self.encode(torch.cat((visual, audio), -1))


class MeasuredField(ConditionalField):
    def sample_endpoint_flow(self, prepared, noise):
        self.eval_base = prepared[1].detach()
        return super().sample_endpoint_flow(prepared, noise)


class MicroMedia(ConditionalMedia):
    field_type = MeasuredField

    def __init__(self, checkpoint):
        super().__init__(attention_residuals=False)
        self.trunk = MicroTrunk(checkpoint)
        self.reader = RegionRead(4096)
        self.reader.image_in = Aligned(4096)
        head = self.visual.head
        head.image_out = Aligned(4096)
        head.writer = RegionWrite(4096)
        core = head.core
        for name in ("frame_code", "global_code"):
            setattr(core, name, nn.Linear(4096, getattr(core, name).out_features))
        raw = core.raw_condition_readout
        raw.local_weights = nn.Conv2d(416, 4096, 1)
        raw.readout = nn.Parameter(torch.zeros(4, 256, 4096))
        self.fusion = Joint4096()
        self.audio_in = nn.Linear(2048, 4096, bias=False)
        self.audio_out = nn.Linear(4096, 2048, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.audio_in.weight)
            self.audio_out.weight.copy_(self.audio_in.weight.T)

    def observed(self, kind, x, wave, valid):
        if kind == "video" and hasattr(self.visual.head, "shift_basis"):
            from motion_condition import encode_motion

            z = self.visual.encode(x[1:])
            prev = self.visual.encode(x[:-1, -1:])
            present = valid.reshape(len(z), -1).any(-1)
            if hasattr(self.reader, "av"):
                from dense_av import observe

                return observe(self, z, prev, wave, valid, present), 1 + present.long()
            code = encode_motion(self, z, prev, present)
            if present.any():
                audio = self.sound.encode_blocks(wave.masked_fill(~valid, 0))[0]
                code = torch.where(present[:, None], self.fusion(code, audio), code)
            return code, 1 + present.long()
        if hasattr(self, "wave_encoder") and wave is not None:
            wave = self.wave_encoder(
                wave if valid is None else wave.masked_fill(~valid, 0)
            )
        code, tag = super().observed(kind, x, wave, valid)
        if kind == "music":
            code = self.audio_in(code)
        if code.size(-1) != 4096:
            raise ValueError("Expected 4096 dimensions for each media position")
        return code, tag

    def reconstruct_music(self, wave, *, block_condition=None):
        if block_condition is None:
            block_condition = self.trunk(*self.observed("music", None, wave, None))
        codes = self.audio_out(block_condition)[None].float()
        sound = self.sound.decode_blocks(codes)
        if hasattr(self, "wave_head"):
            sound = self.wave_head(sound)
        if getattr(self, "match_sound", False):
            from consistent_sound import match_slots

            sound = match_slots(sound, codes, self.sound.analysis.weight)
        return sound, (None, None)
