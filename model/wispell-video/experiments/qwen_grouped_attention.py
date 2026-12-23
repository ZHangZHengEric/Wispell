"""Group-causal Qwen3 for one text prefix and a sequence of four-code audio frames."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _rotate(x, cos, sin):
    u, v = x.chunk(2, -1)
    return x * cos + torch.cat((-v, u), -1) * sin


def _attend(q, k, v, mask=None):
    # Leave KV in GQA form in the persistent cache.
    groups = q.size(1) // k.size(1)
    if mask is None and q.is_cuda and q.dtype != torch.float32:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    return F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(groups, 1),
        v.repeat_interleave(groups, 1),
        attn_mask=mask,
    )


def _local(q, k, v, p):
    b, h, n, d = q.shape
    # A singleton text group has attention weight one.
    text = v[:, :, :p].repeat_interleave(h // v.size(1), 1)
    if n == p:
        return text

    def split(x):
        return (
            x[:, :, p:]
            .unflatten(2, (-1, 4))
            .transpose(1, 2)
            .reshape(-1, x.size(1), 4, d)
        )

    y = _attend(split(q), split(k), split(v))
    y = y.view(b, -1, h, 4, d).transpose(1, 2).flatten(2, 3)
    return torch.cat((text, y), 2) if p else y


def _layer(x, layer, idx, ctx, kv_only=False):
    p, cos, sin, first, mask, cache, offset, capacity = ctx
    a = layer.self_attn
    b, n, _ = x.shape
    z = layer.input_layernorm(x)
    shape = (b, n, -1, a.head_dim)
    # In B, layers 8 and 22 (one-based) are the only all-query global layers.
    sparse = kv_only and idx % 2 == 1 and idx not in (7, 21) and n > p
    if sparse:
        query_input = z.index_select(1, first)
        qc, qs = cos.index_select(2, first), sin.index_select(2, first)
    else:
        query_input, qc, qs = z, cos, sin
    q = a.q_norm(
        a.q_proj(query_input).view(b, query_input.size(1), -1, a.head_dim)
    ).transpose(1, 2)
    k = a.k_norm(a.k_proj(z).view(shape)).transpose(1, 2)
    v = a.v_proj(z).view(shape).transpose(1, 2)
    q, k = _rotate(q, qc, qs), _rotate(k, cos, sin)
    partial = not kv_only and idx % 4 == 1 and n > p
    if idx % 2 == 0 or partial:
        y = _local(q, k, v, p)
    if idx % 2 == 1:
        if cache is not None:
            if idx not in cache:
                cache[idx] = tuple(
                    t.new_empty(b, t.size(1), capacity, t.size(-1)) for t in (k, v)
                )
            kc, vc = cache[idx]
            kc[:, :, offset : offset + n] = k
            vc[:, :, offset : offset + n] = v
            k, v = kc[:, :, : offset + n], vc[:, :, : offset + n]
        if sparse:
            y = _attend(q, k, v, mask[1])
            h = x.index_select(1, first) + a.o_proj(
                y.transpose(1, 2).reshape(b, first.numel(), -1)
            )
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            return x.index_copy(1, first, h)
        if partial:
            cross = _attend(q.index_select(2, first), k, v, mask[1])
            y = y.index_copy(2, first, cross)
        else:
            y = _attend(q, k, v, mask[0])
    x = x + a.o_proj(y.transpose(1, 2).reshape(b, n, -1))
    return x + layer.mlp(layer.post_attention_layernorm(x))


class GroupedQwen:
    def __init__(self, backbone, audio, checkpoint_layers=0, kv_only=False):
        self.kv_only = kv_only
        self.net = backbone
        self.audio = audio
        self.checkpoint_layers = checkpoint_layers
        d = backbone.config.head_dim
        freq = torch.arange(0, d, 2, device=audio.codes.weight.device).float() / d
        self.inv = backbone.config.rope_theta ** (-freq)
        self.slot_inv = 10000.0 ** (-freq[::2])

    def run(self, text, lens, ids=None, cache=None, capacity=0):
        # Left padding ensures one common audio boundary across the batch.
        p = text.size(1) if text is not None else 0
        if ids is not None:
            x = self.audio.codes(ids + self.audio.offset).flatten(1, 2)
            if p:
                x = torch.cat((self.net.embed_tokens(text), x), 1)
        else:
            x = self.net.embed_tokens(text)
        b, n, _ = x.shape
        offset = cache.get("length", 0) if cache is not None else 0
        pos = torch.arange(n, device=x.device)
        pad = (p - lens)[:, None]
        if offset:
            assert n == 4 and not p
            times = lens[:, None] + (offset - cache["prefix"]) // 4
            times = times.expand(b, n)
            pad = cache["pad"]
        else:
            times = torch.where(pos < p, pos, p + (pos - p) // 4)[None, :] - pad
        # Interleaved frequency bands for the two axes.
        slot = torch.where(pos < p, 0, (pos - p) % 4)
        phase = times[..., None] * self.inv
        phase[..., 1::2] = slot[:, None] * self.slot_inv
        phase = phase.repeat(1, 1, 2).unsqueeze(1)
        dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        )
        first = pos if n == p else torch.cat((pos[:p], pos[p::4]))
        if offset:
            keep = torch.arange(offset + n, device=x.device)[None, :] >= pad
            keep = keep[:, None, None, :] if b > 1 else None
            mask = (keep, keep)
        else:
            valid = (times[:, None, :] >= 0) & (times[:, None, :] <= times[:, :, None])
            mask = (valid[:, None], valid[:, None].index_select(2, first))

        # Aligned additive bias keeps SDPA on the memory-efficient kernel even
        # when the text prefix makes the key count indivisible by eight.
        def aligned(allowed):
            if allowed is None:
                return None
            bias = torch.zeros_like(allowed, dtype=dtype).masked_fill_(
                ~allowed, float("-inf")
            )
            return F.pad(bias, (0, -bias.size(-1) % 8))[..., : bias.size(-1)]

        mask = tuple(map(aligned, mask))
        ctx = (
            p,
            phase.cos().to(dtype),
            phase.sin().to(dtype),
            first,
            mask,
            cache,
            offset,
            capacity,
        )
        for i, layer in enumerate(self.net.layers):
            if torch.is_grad_enabled() and i < self.checkpoint_layers:
                x = checkpoint(
                    _layer,
                    x,
                    layer,
                    i,
                    ctx,
                    self.kv_only,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                x = _layer(x, layer, i, ctx, self.kv_only)
        if cache is not None:
            if not offset:
                cache.update(prefix=p, pad=pad)
            cache["length"] = offset + n
        return self.net.norm(x.index_select(1, first))
