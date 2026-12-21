"""Conditional DiT on the actual noisy grid. No access to the initial seed."""

import torch
from image_projection import Aligned, ImageProjection
from spatial_media import SpatialField, SpatialMedia


class ConditionalField(ImageProjection, SpatialField):
    steps = 2
    min_remaining = 0.5

    def endpoint(self, prepared, state, t):
        context, base = prepared
        # The legacy seed argument of DiTField is intentionally empty.
        raw = self.core(context, state, t, torch.zeros_like(state))
        return base.float() + 0.05 * raw.float()

    def forward(self, prepared, state, t, noise=None):
        # Velocity API for callers operating on t < 1.
        return (self.endpoint(prepared, state, t) - state) / (
            1 - t[:, None, None, None]
        ).clamp_min(1e-6)

    def sample_endpoint_flow(self, prepared, noise):
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("sampling steps must be a positive integer")
        x = noise.float()
        for i in range(self.steps):
            t = x.new_full((len(x),), i / self.steps)
            clean = self.endpoint(prepared, x, t)
            x = x + (clean - x) / (self.steps - i)
        return x

    def endpoint_loss(self, prepared, noise, uniform_time, target, counts, one_jump):
        t = ((uniform_time - 0.25) / 0.75).clamp_min(0)
        counts[0].add_((t == 0).sum())
        counts[1].add_(t.numel())
        u = t[:, None, None, None]
        goal = target.detach().float()
        if one_jump:
            # Preserve the formal model's stop-gradient trajectory and loss weighting.
            with (
                torch.no_grad(),
                torch.autocast(
                    noise.device.type,
                    enabled=torch.is_autocast_enabled(noise.device.type),
                    dtype=torch.get_autocast_dtype(noise.device.type),
                    cache_enabled=False,
                ),
            ):
                start = self.endpoint(prepared, noise, torch.zeros_like(t))
            state = torch.lerp(noise, start, u)
        else:
            state = torch.lerp(noise, goal, u)
        clean = self.endpoint(prepared, state, t)
        err = clean - goal
        if one_jump:
            err = err / (1 - u).clamp_min(self.min_remaining)
        return err.square(), clean


class ConditionalMedia(SpatialMedia):
    field_type = ConditionalField

    def __init__(self, *, attention_residuals=True):
        super().__init__(attention_residuals=attention_residuals)
        with torch.random.fork_rng(devices=[]):
            self.reader.image_in = Aligned()
            self.visual.head.image_out = Aligned()
        self.visual.noise_std = 0.08
        self.visual.min_remaining = self.visual.head.min_remaining

    def observed(self, kind, x, wave, valid):
        if kind != "image":
            return super().observed(kind, x, wave, valid)
        code = self.reader.image_in(self.visual.encode_target_grid(x).float())
        return code, code.new_zeros(len(code), dtype=torch.long)
