"""Factorized time attention. The flow reads only *earlier* clean blocks."""

import torch
from torch import nn
from torch.nn import functional as F
from .audio_tokenizer import AudioFlowTokenizer, FullLatentFlow, normalize_qk, Block


class TemporalRead(nn.Module):
    """Attend along time per slot, interleaved with within-block self attention."""

    def __init__(self, d, source, limit, *, qk_norm=False):
        super().__init__()
        self.qk_norm = qk_norm
        self.q = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.kv = nn.Linear(source, 256)
        self.out = nn.Linear(128, d, bias=False)
        self.bias = nn.Parameter(torch.zeros(4, limit + 1))

    def forward(self, x, memory, seg, positions=None, *, projected=False):
        b, t, s, d = x.shape
        n = memory.size(1)
        # Strict inequality even when parallel training provides the whole clean target.
        i = torch.arange(n, device=x.device)
        query = i[-t:].expand(b, -1) if positions is None else positions
        delta = query[:, :, None] - i
        allowed = (
            (seg.gather(1, query)[:, :, None] == seg[:, None, :])
            & (delta > 0)
            & (delta < self.bias.size(1))
        )
        bias = self.bias[:, delta.clamp(0, self.bias.size(1) - 1)].transpose(0, 1)
        mask = bias.masked_fill(~allowed[:, None], float("-inf"))
        # Zero sentinel only on rows with no history.
        mask = torch.cat(
            [
                mask,
                torch.zeros_like(mask[:, :, :, :1]).masked_fill(
                    allowed.any(-1)[:, None, :, None], float("-inf")
                ),
            ],
            -1,
        )

        def heads(a):
            return (
                a.reshape(b, -1, s, 4, 32)
                .permute(0, 2, 3, 1, 4)
                .reshape(b, s * 4, -1, 32)
            )

        q = heads(self.q(x))
        k, v = [F.pad(heads(a), (0, 0, 0, 1)) for a in (memory if projected else self.kv(memory)).chunk(2, -1)]
        if self.qk_norm:
            q, k = normalize_qk(q, k)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.repeat(1, s, 1, 1).to(q.dtype)
        )
        return x + self.out(
            a.reshape(b, s, 4, t, 32).permute(0, 3, 1, 2, 4).reshape(b, t, s, 128)
        )


class TimeBlock(Block):
    """Per-layer adaLN-Zero for the residual velocity field only."""

    def __init__(self, width, qk_norm):
        super().__init__(width, qk_norm=qk_norm)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ff[0] = nn.LayerNorm(width, elementwise_affine=False)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x, mask, time):
        b, n, d = x.shape
        shift, scale, gate, shift_f, scale_f, gate_f = self.mod(time)[:, None].chunk(6, -1)
        h = self.norm(x) * (1 + scale) + shift
        q, k, v = self.qkv(h).reshape(b, n, 3, d // 64, 64).permute(2, 0, 3, 1, 4).unbind()
        if self.qk_norm:
            q, k = normalize_qk(q, k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + gate * self.proj(y.transpose(1, 2).reshape(b, n, d))
        h = self.ff[0](x) * (1 + scale_f) + shift_f
        return x + gate_f * self.ff[3](self.ff[2](self.ff[1](h)))


class CausalAudioTokenizer(AudioFlowTokenizer):
    def __init__(self, length=64, id_embedding=False, mode_marker=False, slots=32, residual=False, residual_scale="none", *, large120=False, isolate_flow=False, direct_same_layer=False, flow_shape=None, history_blocks=None, flow_qk_norm=False, flow_adaln=False, full_latent_flow=False, direct_tokens=False):
        if slots not in (32, 64, 128) or (residual and (not mode_marker or id_embedding)):
            raise ValueError("residual mode requires deterministic training without ID embedding")
        if (large120 or isolate_flow) and not residual:
            raise ValueError("large120 and flow isolation require residual mode")
        if direct_same_layer and not residual:
            raise ValueError("same-layer Direct requires residual mode")
        if full_latent_flow and not (residual and isolate_flow and residual_scale == "none"):
            raise ValueError("full-latent Flow requires isolated Direct conditioning without scaling")
        if direct_tokens and not (full_latent_flow and slots == 128):
            raise ValueError("Direct tokens require full-latent Flow and Direct128")
        self.direct_tokens = direct_tokens
        self.full_latent_flow = full_latent_flow
        self.direct_same_layer = direct_same_layer
        self.isolate_flow = isolate_flow
        enc_width, flow_width = (512, 768) if large120 else (384, 512)
        flow_depth = 11 if large120 else (3 if residual else 8)
        if flow_shape is not None:
            flow_width, flow_depth = flow_shape
            if not residual or flow_width <= 0 or flow_width % 64 or flow_depth < 3:
                raise ValueError("invalid residual Flow width or depth")
        super().__init__(id_embedding=id_embedding, slots=slots,
                         depth=flow_depth,
                         encoder_width=enc_width, encoder_depth=6 if large120 else 3,
                         flow_width=flow_width, flow_qk_norm=flow_qk_norm)
        if flow_adaln:
            if not residual:
                raise ValueError("flow_adaln needs residual flow")
            self.flow.blocks = nn.Sequential(
                *(TimeBlock(flow_width, flow_qk_norm) for _ in range(flow_depth)),
                nn.LayerNorm(flow_width),
            )
        self.slots = slots
        self.residual = residual
        self.memory_dim = 128 + 6 * (slots // 32)
        self.length = length
        # Count previous blocks only. Keep the training pack length independent.
        if history_blocks is None:
            history_blocks = 16 if flow_shape is not None and tuple(flow_shape) == (1024, 24) else length - 1
        if not 1 <= history_blocks < length:
            raise ValueError("history_blocks must be in [1, length-1]")
        self.history_blocks = history_blocks
        self.enc_read = TemporalRead(enc_width, enc_width, history_blocks)
        self.dec_read = TemporalRead(flow_width, self.memory_dim, history_blocks, qk_norm=flow_qk_norm)
        if residual:
            self.direct = FullLatentFlow(depth=7 if large120 else 5, slots=slots)
            self.direct_read = TemporalRead(512, 512 if direct_same_layer else self.memory_dim, history_blocks)
            self.base_condition = nn.Linear(128, flow_width)
        elif mode_marker:
            self.deterministic_marker = nn.Parameter(torch.zeros(512))

        if direct_tokens:
            # Keep the acoustic positions of the original Flow. Direct itself
            # still uses the original 128 discrete slots and its own positions.
            if flow_adaln:
                raise ValueError("G1 Direct-token Flow uses plain LayerNorm")
            del self.flow.code, self.flow.blank, self.flow.time, self.flow.freq
            # Canonicalize the singleton stride for the DDP gradient bucket.
            pos = self.flow.pos[:, -32:].detach().clone(memory_format=torch.contiguous_format)
            self.flow.pos = nn.Parameter(pos)
            self.flow.token_type = nn.Parameter(torch.randn(1, 2, flow_width) * 0.02)

        if residual_scale not in ("none", "ema", "predict") or (not residual and residual_scale != "none"):
            raise ValueError("invalid residual scale")
        self.residual_scale = residual_scale
        if residual_scale == "ema":
            self.register_buffer("scale_moments", torch.tensor([0., 1.]))
        elif residual_scale == "predict":
            self.scale_head = nn.Sequential(nn.Linear(129, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.zeros_(self.scale_head[-1].bias)

    def scale_for(self, base):
        if self.residual_scale == "ema":
            mean, second = self.scale_moments.unbind()
            return (second - mean.square()).clamp_min(.01).sqrt().clamp_max(4.).expand(base.shape[:2])
        if self.residual_scale == "predict":
            # Only decoded features are available at inference. Train the
            # scalar head separately, without gradients into the decoder.
            with torch.autocast(base.device.type, enabled=False):
                power = base.detach().float().square().mean(-2)
                features = torch.cat((power, power.mean(-1, keepdim=True)), -1)
                return self.scale_head(features.clamp_min(1e-8).log() * .5).squeeze(-1).clamp(-2.302585093, 1.386294361).exp()
        return base.new_ones(base.shape[:2])

    def quantize(self, z, seg):
        b, n = seg.shape
        e = self.encoder
        h = torch.cat(
            [e.inp(z.flatten(0, 1)) + e.pos, e.queries.expand(b * n, -1, -1)], 1
        )
        h = e.blocks[0](h, e.mask).reshape(b, n, 32 + self.slots, -1)
        h = self.enc_read(h, h, seg).flatten(0, 1)
        for layer in e.blocks[1:]:
            h = layer(h, e.mask)
        return e.fsq(e.out(h[:, 32:]).reshape(b, n, self.slots, 5))

    def memory(self, z, q, keep):
        valid = torch.arange(self.slots, device=z.device) < keep[..., None]
        # Preserve each prefix ID and its mask. Slots i and i+32 share history row i.
        codes = torch.cat([q * valid[..., None], valid[..., None].float()], -1)
        codes = codes.unflatten(-2, (self.slots // 32, 32)).transpose(-3, -2).flatten(-2)
        return torch.cat([z, codes], -1)

    def velocity(self, x, t, q, keep, mem, seg, ids=None, deterministic=None, *, direct=False, base=None, positions=None, direct_cache=None):
        b, n = x.shape[:2]
        f = self.direct if direct else self.flow
        read = self.direct_read if direct else self.dec_read
        if not direct and self.direct_tokens:
            # G1 learns an autonomous field. Keep positions, roles and past context.
            # Only the frozen Direct branch below uses its original constant time.
            cond = self.base_condition(base.flatten(0, 1)) + f.pos + f.token_type[:, :1]
            state = f.noisy(x.flatten(0, 1)) + f.pos + f.token_type[:, 1:]
            h = torch.cat((cond, state), 1)
            extra_mask = None
        else:
            phase = t.reshape(-1, 1) * f.freq
            time = f.time(torch.cat([phase.sin(), phase.cos()], -1))
            visible = torch.arange(self.slots, device=x.device) < keep.reshape(-1, 1)
            codes = f.code(q.flatten(0, 1))
            if hasattr(f, "id_embedding"):
                codes = codes + f.id_embedding(ids.flatten(0, 1))
            if deterministic is not None:
                time = time + deterministic.reshape(-1, 1) * self.deterministic_marker
            codes = torch.where(visible[..., None], codes, f.blank)
            noisy = f.noisy(x.flatten(0, 1))
            if base is not None:
                noisy = noisy + self.base_condition(base.flatten(0, 1))
            h = torch.cat([codes, noisy], 1) + f.pos + time[:, None]
            extra_mask = None
            if self.slots == 128:
                # The first 64 slots keep the original learned blank convention.
                # Extra blanks must not change the attention denominator for short prefixes.
                keys = F.pad(visible[:, 64:], (64, 32), value=True)
                extra_mask = keys[:, None, None, :]
        for j, layer in enumerate(f.blocks):
            if isinstance(layer, TimeBlock):
                h = layer(h, extra_mask, time)
            elif not direct and torch.is_grad_enabled() and j < getattr(self, "flow_checkpoint_layers", 0):
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(layer, h, extra_mask, use_reentrant=False, preserve_rng_state=False)
            else:
                h = layer(h) if extra_mask is None or isinstance(layer, nn.LayerNorm) else layer(h, extra_mask)
            if j == 2 and mem is not None:
                features = h[:, -32:].reshape(b, n, 32, -1)
                if direct and self.direct_same_layer:
                    # Before the temporal residual, all blocks are independent.
                    kv = read.kv(features)
                    if direct_cache is not None:
                        kv = torch.cat([*direct_cache, kv], dim=1)
                        direct_cache[:] = [kv[:, -self.history_blocks:].contiguous()]
                    elif mem.size(1) != n:
                        raise ValueError("streaming Direct needs its own history")
                    hist = read(features, kv, seg, positions, projected=True)
                else:
                    hist = read(features, mem, seg, positions)
                h = torch.cat([h[:, :-32], hist.flatten(0, 1)], 1)
        return f.velocity(h[:, -32:]).float().reshape_as(x)

    def dual_history(self, z, keep, t, eps, seg, ids, q, indices):
        # Both direct paths see exactly the same codes. Only the decoder's
        # temporal read is disabled for local reconstruction.
        mem = self.memory(z, q, keep)
        direct, flow = [], []
        rows = torch.arange(len(z), device=z.device)[:, None]
        for history, pos in zip((None, mem), indices):
            y = self.velocity(torch.zeros_like(z), torch.zeros_like(t), q, keep,
                              history, seg, direct=True)
            direct.append(y)
            # Sparse queries retain their original offsets in full history.
            ix = (rows, pos)
            base = y.detach()[ix]
            target = z[ix] - base
            tau = t[ix]
            noisy = eps[ix].lerp(target, tau[..., None, None])
            v = self.velocity(noisy, tau, q.detach()[ix], keep[ix],
                              None if history is None else history.detach(),
                              seg, base=base, positions=pos)
            err = (v - (target - eps[ix])).square().mean((-1, -2))
            estimate = base + noisy + (1 - tau[..., None, None]) * v
            flow.append((err, estimate))
        return ids, direct, flow

    def forward(self, z, keep, t, eps, seg, deterministic=None, endpoint=False, flow_indices=None, *, decoder_only_mel=False, rollout_two=False, period_pos=None):
        if decoder_only_mel and not (self.isolate_flow and endpoint and flow_indices is None and self.residual_scale == "none"):
            raise ValueError("decoder-only Mel requires isolated unscaled residual training")
        ids, q = self.quantize(z, seg)
        if self.full_latent_flow and not rollout_two:
            if not self.direct_tokens or decoder_only_mel or flow_indices is not None:
                raise ValueError("Continuous full-latent Flow requires isolated Direct tokens")
            # F3 uses the same clean Direct condition and strictly past memory as F2.
            mem = self.memory(z, q, keep).detach()
            base = self.velocity(torch.zeros_like(z), torch.zeros_like(t), q, keep,
                                 mem, seg, direct=True).detach()
            tau = t[..., None, None]
            state = eps.lerp(z, tau)
            v = self.velocity(state, t, q.detach(), keep, mem, seg, base=base)
            err = (v - (z - eps)).square().mean((-1, -2))
            if endpoint:
                if period_pos is not None:
                    # Same codes, Direct features and strictly earlier history as the FM path.
                    ix = torch.arange(len(z),device=z.device)[:,None], period_pos
                    sample = eps[ix]
                    cond = base[ix]
                    for j in range(8):
                        dv = self.velocity(sample, t.new_full(period_pos.shape,j/8),
                                           q.detach()[ix],keep[ix],mem,seg,ids[ix],
                                           positions=period_pos,base=cond)
                        sample = sample + dv/8
                    return err, ids, state + (1-tau)*v, sample
                return err, ids, state + (1 - tau) * v
            return err, ids
        if rollout_two:
            if not (self.residual and self.isolate_flow and self.residual_scale == "none"
                    and endpoint and flow_indices is None and not decoder_only_mel):
                raise ValueError("Two-step rollout needs isolated unscaled residual Flow")
            # Teacher-forced past only. Both Euler evaluations stay in the graph.
            pred = self.sample_latent(eps, q.detach(), keep, self.memory(z, q, keep).detach(),
                                      seg, ids, steps=2)
            return (pred - z).square().mean((-1, -2)), ids, pred
        if flow_indices is not None:
            return self.dual_history(z, keep, t, eps, seg, ids, q, flow_indices)
        if self.residual:
            if deterministic is None:
                raise ValueError("missing branch mask")
            mem = self.memory(z, q, keep)
            direct = self.velocity(torch.zeros_like(z), torch.zeros_like(t), q, keep, mem, seg, direct=True)
            base = direct.detach()
            residual = z - base
            if self.residual_scale != "none":
                scale = self.scale_for(base)
                stats = torch.stack((residual.mean((-1,-2)), residual.square().mean((-1,-2))), -1).detach()
                target_scale = (stats[...,1] - stats[...,0].square()).clamp_min(.01).sqrt().clamp_max(4.)
                scale_err = (scale.log() - target_scale.log()).square()
                residual = residual / scale.detach()[...,None,None]
            noisy = eps.lerp(residual, t[..., None, None])
            # Both the current code and the codes embedded in history carry STE gradients.
            if self.isolate_flow:
                q, mem = q.detach(), mem.detach()
            v = self.velocity(noisy, t, q, keep, mem, seg, base=base)
            det_err = (direct - z).square().mean((-1, -2))
            flow_err = (v - (residual - eps)).square().mean((-1, -2))
            err = torch.where(deterministic, det_err, flow_err)
            if endpoint:
                if self.residual_scale != "none":
                    estimate = base + scale.detach()[...,None,None] * (noisy + (1 - t[...,None,None])*v)
                    return err, ids, torch.where(deterministic[...,None,None], direct, estimate), scale_err, stats, scale.detach()
                if decoder_only_mel:
                    # Replay only Direct, sharing its weights. Disconnect both FSQ paths
                    # for the spectral objective while keeping det_err fully connected.
                    direct = self.velocity(torch.zeros_like(z), torch.zeros_like(t),
                                           q.detach(), keep, mem.detach(), seg, direct=True)
                estimate = base + noisy + (1 - t[..., None, None]) * v
                return err, ids, torch.where(deterministic[..., None, None], direct, estimate)
            return err, ids
        if deterministic is not None:
            t = t.masked_fill(deterministic, 0.)
            eps = eps.masked_fill(deterministic[..., None, None], 0.)
        x = eps.lerp(z, t[..., None, None])
        v = self.velocity(x, t, q, keep, self.memory(z, q, keep), seg, ids, deterministic)
        # With t=0 and eps=0 this is direct clean-latent regression.
        err = (v - (z - eps)).square().mean((-1, -2))
        if endpoint:
            return err, ids, x + (1 - t[..., None, None]) * v
        return err, ids

    @torch.no_grad()
    def encode(self, z, k=None, segments=None):
        k = self.slots if k is None else k
        if z.ndim != 4 or not 1 <= k <= self.slots:
            raise ValueError("expected [batch,time,32,128], valid prefix length")
        seg = torch.zeros(z.shape[:2], device=z.device, dtype=torch.long)
        return self.quantize(z, seg if segments is None else segments)[0][..., :k]

    def sample_latent(self, x, q, keep, mem, seg, ids, steps, start=0., direct_cache=None):
        # Compute the base once, outside the integration loop.
        base = None
        if self.residual:
            base = self.velocity(torch.zeros_like(x), x.new_zeros(keep.shape),
                                 q, keep, mem, seg, direct=True, direct_cache=direct_cache)
            if steps == 0:
                return base
        elif steps == 0:
            if not hasattr(self, "deterministic_marker"):
                raise ValueError("no direct branch")
            return self.velocity(torch.zeros_like(x), x.new_zeros(keep.shape), q, keep,
                                 mem, seg, ids, torch.ones_like(keep, dtype=torch.bool))
        dt = (1 - start) / steps
        for i in range(steps):
            t = x.new_full(keep.shape, start + i * dt)
            x = x + dt * self.velocity(x, t, q, keep, mem, seg, ids, base=base)
        # Flow C integrates in the full latent space. Direct conditions both
        # evaluations, but only the zero-step baseline returns Direct itself.
        if base is not None and self.full_latent_flow:
            return x
        if base is not None and self.residual_scale != "none":
            x = x * self.scale_for(base)[...,None,None]
        return x if base is None else base + x

    @torch.no_grad()
    def decode_block(self, ids, x, steps=8, history=None, segments=None):
        b, k = ids.shape
        if (
            not 1 <= k <= self.slots
            or steps < 0
            or ids.dtype not in (torch.int32, torch.int64)
            or not ((ids >= 0) & (ids < 8192)).all()
        ):
            raise ValueError("invalid FSQ prefix or step count")
        q = F.pad(self.encoder.fsq.unpack(ids), (0, 0, 0, self.slots - k))[:, None]
        keep = ids.new_full((b, 1), k)
        # Flow stores the final reconstructed latent and FSQ codes, while
        # Direct stores only its layer-3 projected keys and values.
        direct_cache = None
        if self.direct_same_layer:
            history, direct_cache = (None, []) if history is None else (history[0], [history[1]])
        blank = x.new_zeros((b, 1, 32, self.memory_dim))
        mem = blank if history is None else torch.cat([history, blank], 1)
        seg = (
            ids.new_zeros(mem.shape[:2])
            if segments is None
            else segments[:, -mem.size(1) :]
        )
        x = x[:, None].float()
        padded = F.pad(ids, (0, self.slots - k))[:, None]
        x = self.sample_latent(x, q, keep, mem, seg, padded, steps, direct_cache=direct_cache)
        mem[:, -1:] = self.memory(x, q, keep)
        history = mem[:, -self.history_blocks :].contiguous()
        if self.direct_same_layer:
            history = (history, direct_cache[0])
        return x[:, 0], history

    @torch.no_grad()
    def decode(self, ids, steps=8, noise=None, segments=None):
        if noise is None:
            noise = torch.randn(*ids.shape[:2], 32, 128, device=ids.device)
        history = None
        ys = []
        for i in range(ids.size(1)):
            y, history = self.decode_block(
                ids[:, i],
                noise[:, i],
                steps,
                history,
                None if segments is None else segments[:, : i + 1],
            )
            ys.append(y)
        return torch.stack(ys, 1)


class MusicMarkers:
    """Qwen control IDs surrounding each block. -1 is an absent control."""

    def __init__(self, tokenizer_dir):
        import json
        from pathlib import Path

        ids = json.loads((Path(tokenizer_dir) / "added_tokens.json").read_text())
        self.start, self.frame, self.end = [
            ids[f"<|music_{name}|>"] for name in ("start", "frame", "end")
        ]
        if len({self.start, self.frame, self.end}) != 3:
            raise ValueError("invalid music vocabulary")

    def pack(self, starts):
        starts = starts.bool().clone()
        starts[:, 0] = True
        ends = F.pad(starts[:, 1:], (0, 1), value=True)
        return torch.stack(
            [
                torch.where(starts, self.start, -1),
                torch.full_like(starts, self.frame, dtype=torch.long),
                torch.where(ends, self.end, -1),
            ],
            -1,
        )

    def segments(self, control):
        begin, frame, end = control.unbind(-1)
        reset = (begin == self.start) | F.pad(
            end[:, :-1] == self.end, (1, 0), value=True
        )
        return (reset | (frame != self.frame)).long().cumsum(1)
