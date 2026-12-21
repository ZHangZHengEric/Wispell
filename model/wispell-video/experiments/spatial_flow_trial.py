"""Controlled reconstruction variants. Production spatial path lives in spatial_media."""

import torch
from learned_media import LearnedMedia
from spatial_media import RegionRead, RegionWrite, SpatialField, SpatialMedia
from head_factorial_models import planes


class TrialField(SpatialField):
    def residual_velocity(self, prepared, state, t):
        cond, base = prepared
        # Add the coarse condition to the layout. The velocity never sees the original seed.
        layout = cond[1] + self.core.patch(planes(base))
        c = (cond[0], layout, *cond[2:])
        raw = self.core(c, state, t, torch.zeros_like(state)).float()
        return raw - state / (1 - t[:, None, None, None]).clamp_min(0.5)

    def solve(self, prepared, noise):
        x = noise.float() * (2 * self.sigma) if self.rf else noise
        for j in range(self.steps):
            t = noise.new_full((len(x),), j / self.steps)
            vel = (
                self.residual_velocity(prepared, x, t)
                if self.rf
                else self(prepared, x, t, noise)
            )
            x = x + vel / self.steps
        return prepared[1] + x if self.rf else x


def residual_loss(self, prepared, noise, uniform_time, target_grid):
    t = ((uniform_time - 0.25) / 0.75).clamp_min(0)
    zeros = (t == 0).sum()
    self.flow_time_counts[0].add_(zeros)
    self.flow_time_counts[1].add_(t.numel())
    u = t[:, None, None, None]
    base = prepared[1]
    r = target_grid.detach().float() - base.detach()
    eps = noise.float() * (2 * self.head.sigma)
    state = torch.lerp(eps, r, u)
    vel = self.head.residual_velocity(prepared, state, t)
    return (vel - (r - eps)).square(), base + state + (1 - u) * vel


class TrialMedia(LearnedMedia):
    field_type = TrialField

    def __init__(self, arm, *, attention_residuals=True):
        super().__init__(attention_residuals=attention_residuals)
        assert arm in ("A", "B", "C", "D")
        v = self.visual
        v.head.steps = 2
        v.head.rf = arm in ("C", "D")
        v.head.sigma = 0.025
        if v.head.rf:
            v.one_jump_loss = residual_loss.__get__(v)
        if arm in ("B", "D"):
            self.reader = RegionRead()
            v.head.writer = RegionWrite()

    def observed(self, kind, x, wave, valid):
        if hasattr(self, "reader") and kind != "music":
            return SpatialMedia.observed(self, kind, x, wave, valid)
        return super().observed(kind, x, wave, valid)
