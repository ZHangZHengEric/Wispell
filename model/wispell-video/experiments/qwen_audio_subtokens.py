"""Qwen3 + causal 24 kHz EnCodec at 3 kbps. One outer position per audio frame."""

import torch
from torch import nn
from torch.nn import functional as F


class AudioSubtokens(nn.Module):
    # Each row of IDs is a *complete* frame. No delay or target-frame conditioning.
    def __init__(self, width, window=4):
        super().__init__()
        self.window = window
        self.codes = nn.Embedding(4096, width)
        self.query = nn.Parameter(torch.empty(width))
        self.out = nn.Linear(width, 4096, bias=False)
        nn.init.normal_(self.codes.weight, std=0.01)
        nn.init.normal_(self.query, std=0.01)
        nn.init.normal_(self.out.weight, std=0.005)
        self.register_buffer("offset", torch.arange(4) * 1024, persistent=False)

    def _rope(self, k):
        # Relative to query (current time, slot 0). Disjoint rotation planes.
        d = k.size(-1)
        assert d % 4 == 0
        w = self.window
        time = torch.arange(1 - w, 1, device=k.device).repeat_interleave(4)
        slot = torch.arange(1, 5, device=k.device).repeat(w)
        freq = 10000.0 ** (-torch.arange(d // 4, device=k.device).float() / (d // 4))
        phase = torch.cat([time[:, None] * freq, slot[:, None] * freq], -1)
        c, s = phase.cos().to(k.dtype), phase.sin().to(k.dtype)
        u, v = k.chunk(2, -1)
        return torch.cat((u * c - v * s, v * c + u * s), -1)

    def read(self, layer, local, query=None):
        """Use shared Qwen GQA weights. Never add the four code embeddings together."""
        b, t, slots, width = local.shape
        a = layer.self_attn
        d, w = a.head_dim, self.window
        if query is None:
            query = self.query.expand(b, t, width)
        q = a.q_norm(a.q_proj(layer.input_layernorm(query)).view(b, t, -1, d))
        src = layer.input_layernorm(local)
        k = a.k_norm(a.k_proj(src).view(b, t, slots, -1, d))
        v = a.v_proj(src).view_as(k)

        def windows(z):
            z = F.pad(z, (0, 0, 0, 0, 0, 0, w - 1, 0)).unfold(1, w, 1)
            return z.permute(0, 1, 3, 5, 2, 4).flatten(3, 4)

        k, v = self._rope(windows(k)), windows(v)
        valid = (
            torch.arange(t, device=k.device)[:, None]
            + torch.arange(1 - w, 1, device=k.device)[None, :]
            >= 0
        )
        mask = valid.repeat_interleave(4, -1)[None, :, None, None, :]
        q = q.reshape(b, t, k.shape[2], -1, d)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return a.o_proj(y.flatten(2))

    def frame_inputs(self, backbone, ids):
        local = self.codes(ids + self.offset)
        summary = self.read(backbone.layers[0], local)
        return summary, local

    def predict(self, backbone, states, local):
        # states includes music_start. Row i predicts frame i, reading only frames < i.
        detail = self.read(backbone.layers[-1], local, states[:, 1:])
        return self.out(states + F.pad(detail, (0, 0, 1, 0))).float()
