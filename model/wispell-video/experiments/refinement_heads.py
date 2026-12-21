"""Input-only visual conditioning and block-local waveform synthesis."""

import torch
from torch import nn
from torch.nn import functional as F

from head_factorial_models import grid, planes
from native_grid_dit import GridDiT


class AudioSlots(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", idx.clone())

    def forward(self, x):
        return x.index_select(-1, self.idx)


class WaveHead(nn.Module):
    """Five waveform samples per step. Nothing crosses a 4000-sample boundary."""

    def __init__(self):
        super().__init__()
        self.analysis = nn.Conv1d(5, 64, 5, padding=2)
        self.phase = nn.Parameter(torch.randn(1, 64, 25) * 0.02)
        self.filters = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d),
                nn.SiLU(),
                nn.Conv1d(64, 64, 1),
            )
            for d in (1, 2, 4, 1)
        )
        self.output = nn.Conv1d(64, 5, 1)
        # Paired SiLU responses start at the codec waveform. There is no
        # skip from the input waveform to the output samples.
        with torch.no_grad():
            for m in self.filters:
                m[-1].weight.mul_(0.025)
                m[-1].bias.zero_()
            self.analysis.weight[:10].zero_()
            self.analysis.bias[:10].zero_()
            self.analysis.weight[:5, :, 2].copy_(torch.eye(5))
            self.analysis.weight[5:10, :, 2].copy_(-torch.eye(5))
            self.phase[:, :10].zero_()
            self.output.weight.zero_()
            self.output.bias.zero_()
            self.output.weight[:, :5, 0].copy_(torch.eye(5))
            self.output.weight[:, 5:10, 0].copy_(-torch.eye(5))

    def forward(self, wave):
        x = wave.float().reshape(-1, 800, 5).transpose(1, 2)
        rms = (x.square().mean((1, 2), keepdim=True) + 1e-8).sqrt().detach()
        h = F.silu(self.analysis(x / rms).float() + self.phase.repeat(1, 1, 32))
        for m in self.filters:
            h = h + m(h).float()
        return (self.output(h).float() * rms).transpose(1, 2).reshape_as(wave)


def state_features(state, spatial, t, sigma):
    # On a straight path the centered state is (1-t)*noise + t*(goal-layout).
    # At t=0, the patch embedding sees unit-variance noise in both arms.
    u = t.float()[:, None, None, None]
    scale = sigma * ((1 - u).square() + u.square()).sqrt()
    return (state.float() - u * spatial.float()) / scale


class NeighbourBias(nn.Module):
    """Bias a subset of spatial heads towards nearby cells, leaving one global."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "centers",
            torch.tensor(
                [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0], [0, 0], [0, 0], [0, 0]]
            ).float(),
        )
        self.register_buffer(
            "precision", torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.125, 0.0])
        )

    def forward(self, h, w):
        ix = torch.arange(h * w, device=self.centers.device)
        coords = torch.stack((ix // w, ix % w), -1).float()
        offset = coords[None, :, :] - coords[:, None, :]
        rel = offset - self.centers[:, None, None, :]
        return -self.precision[:, None, None] * rel.square().sum(-1)


class LocalOnlyBlock(nn.Module):
    """Keep the original positions of the four local convolutions."""

    def forward(self, x, cond, memory, *, spatial_bias=None):
        return x


class RefineDiT(GridDiT):
    """Only the entrance FFN receives content. Later modulation uses time alone."""

    def __init__(self, memory):
        super().__init__(memory)
        del self.global_code
        self.slot = nn.Linear(32, 256, bias=False)
        self.entry = nn.Sequential(
            nn.Linear(512, 1024), nn.SiLU(), nn.Linear(1024, 512)
        )
        self.local = nn.ModuleDict(
            {
                str(i): nn.Sequential(
                    nn.Conv2d(512, 128, 1), nn.SiLU(), nn.Conv2d(128, 512, 3, padding=1)
                )
                for i in (0, 3, 7, 11)
            }
        )
        with torch.no_grad():
            pair = torch.cat((torch.eye(512), -torch.eye(512)))
            self.entry[0].weight.copy_(pair)
            self.entry[0].bias.zero_()
            self.entry[2].weight.copy_(pair.T)
            self.entry[2].bias.zero_()
            for m in self.local.values():
                m[-1].weight.mul_(0.01)
                m[-1].bias.zero_()

    def remove_transformer(self):
        """Match the no_transformer evaluation path from the first update.

        Time and history projections only feed the removed blocks. Remove
        their parameters as well so the optimizer contains no dead branches.
        """
        self.blocks = nn.ModuleList(LocalOnlyBlock() for _ in self.blocks)
        self.time = self.mod = self.memory = None

    def prepare(self, hidden, history, *, memory=None):
        mem, raw = super().prepare(hidden, history, memory=memory)
        if hasattr(self, "motion"):
            return mem, history[-1][..., -256:].float(), raw
        return mem, raw

    def forward(self, ctx, spatial, state, t):
        memory, raw = ctx[0], ctx[-1]
        b, h, w, channels = state.shape
        f = channels // 256
        layout = planes(spatial) / 0.08
        xy = torch.stack(
            torch.meshgrid(
                torch.arange(h, device=t.device),
                torch.arange(w, device=t.device),
                indexing="ij",
            ),
            -1,
        )
        angle = xy[..., None] * self.freq
        pos = torch.cat((angle.sin(), angle.cos()), -1).flatten(-2).repeat(1, 1, 2)
        # A position-dependent view of all 4096 coordinates, including AV audio.
        slots = self.slot(raw.reshape(b, 8, 16, 32) / 0.08)
        slots = F.interpolate(
            slots.permute(0, 3, 1, 2).float(),
            (h, w),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        if hasattr(self, "innovation_std"):
            observed = state_features(state, spatial, t, self.innovation_std)
        else:
            observed = state / 0.08
        feature = self.patch(planes(observed)).permute(0, 2, 3, 1)
        feature = feature.unflatten(0, (b, f)) + self.phase[:f, None, None] + 0.05 * pos
        feature = feature + 0.1 * slots[:, None]
        layout = layout.permute(0, 2, 3, 1).unflatten(0, (b, f))
        if len(ctx) >= 3 and ctx[1] is not None:
            feature = feature + self.motion(layout - ctx[1][:, None] / 0.08)
        x = self.entry(torch.cat((layout, feature), -1)).float()
        cond = None
        if self.time is not None:
            phase = t[:, None] * 1000 * self.freq
            cond = self.mod(self.time(torch.cat((phase.cos(), phase.sin()), -1))).view(
                b, 2, -1
            )
        bias = self.spatial_bias(h, w) if hasattr(self, "spatial_bias") else None
        for i, block in enumerate(self.blocks):
            if str(i) in self.local:
                local = self.local[str(i)](x.flatten(0, 1).permute(0, 3, 1, 2))
                x = x + local.permute(0, 2, 3, 1).unflatten(0, (b, f))
            if i == 0 and len(ctx) == 4 and hasattr(block, "evidence"):
                x = block(x, cond, memory, spatial_bias=bias, evidence=ctx[2])
            elif i == 0 and len(ctx) == 4 and hasattr(block, "feedback"):
                # The previous clean estimate is never added to the output.
                # Scale its innovation separately from the noisy ODE state.
                delta = (ctx[2].float() - spatial.float()) / 0.01
                value = delta.unflatten(-1, (f, 256)).permute(0, 3, 1, 2, 4)
                x = block(x, cond, memory, spatial_bias=bias, feedback=torch.asinh(value))
            elif bias is None:
                x = block(x, cond, memory)
            else:
                x = block(x, cond, memory, spatial_bias=bias)
        y = self.output(x).float() * 0.08
        return grid(y.flatten(0, 1).permute(0, 3, 1, 2), f)


def cell_objective(error, weight, floor):
    """Bound the extra gradient per frame and cell, including near zero."""
    if floor <= 0 or weight < 0:
        raise ValueError("Expected a positive floor and nonnegative weight")
    mse = error.float().unflatten(-1, (-1, 256)).mean(-1)
    return mse + weight * ((mse + floor**2).sqrt() - floor)


def with_prediction(prepared, previous):
    if previous is None:
        return prepared
    ctx, spatial = prepared
    if len(ctx) not in (2, 3) or previous.shape != spatial.shape:
        raise ValueError("expected a fresh condition and matching clean grid")
    history = ctx[1] if len(ctx) == 3 else None
    return (ctx[0], history, previous.detach(), ctx[-1]), spatial


def feedback_prefix(head, prepared, noise, steps, stop):
    """Replay a prefix without mutating the condition or storing cross-span state."""
    if not isinstance(steps, int) or not 0 <= stop <= steps or steps < 1:
        raise ValueError("invalid Euler prefix")
    state = noise.float()
    previous = None
    for i in range(stop):
        t = state.new_full((len(state),), i / steps)
        previous = head.endpoint(with_prediction(prepared, previous), state, t)
        state = state + (previous - state) / (steps - i)
    return state, previous


def solver_state(head, prepared, noise, u, goal, *, feedback=False):
    """One draw per span. Match the actual solver's distribution of states.

    50% noise, 25% straight teacher interpolants, 25% self-generated
    trajectories. Each length in {2,4,8,16} has probability 1/16 overall.
    Stop gradients through the sampler only. The final call always uses the
    original differentiable condition and all trainable weights.
    """
    draw = float(u[0])
    if draw < 0.5:
        if feedback:
            return noise.float(), torch.zeros_like(u), None
        return noise.float(), torch.zeros_like(u)
    if draw < 0.75:
        t = u.clone()
        t[0] = (t[0] - 0.5) * 4
        if feedback:
            # Teacher interpolants are training-only, never a clean feedback signal.
            return torch.lerp(noise.float(), goal, t[:, None, None, None]), t, None
        return torch.lerp(noise.float(), goal, t[:, None, None, None]), t
    scaled = (draw - 0.75) * 16
    index = int(scaled)
    steps = 2 << index
    stop = 1 + int((scaled - index) * (steps - 1))
    if feedback:
        state, previous = feedback_prefix(head, prepared, noise, steps, stop)
        return state, u.new_full(u.shape, stop / steps), previous
    state = noise.float()
    for j in range(stop):
        t = u.new_full(u.shape, j / steps)
        clean = head.endpoint(prepared, state, t)
        state = state + (clean - state) / (steps - j)
    return state, u.new_full(u.shape, stop / steps)


def rollout_loss(head, prepared, noise, u, target, counts):
    goal = target.detach().float()
    # Never retain a no-grad autocast weight cache for the trainable call.
    with (
        torch.no_grad(),
        torch.autocast(
            noise.device.type,
            enabled=torch.is_autocast_enabled(noise.device.type),
            cache_enabled=False,
        ),
    ):
        if getattr(head, "use_feedback", False):
            state, t, previous = solver_state(head, prepared, noise, u, goal, feedback=True)
            prepared = with_prediction(prepared, previous)
        elif getattr(head, "solver_training", False):
            state, t = solver_state(head, prepared, noise, u, goal)
        else:
            # Original control: 50% noise, 25% teacher, 25% first-call estimate.
            t = (u * 4 - 2).clamp_min(0).remainder(1)
            first = head.endpoint(prepared, noise, torch.zeros_like(t))
            use_self = (u >= 0.75)[:, None, None, None]
            end = torch.where(use_self, first.float(), goal)
            state = torch.lerp(noise.float(), end, t[:, None, None, None])
    counts[0].add_((t == 0).sum())
    counts[1].add_(t.numel())
    if getattr(head, "layout_weight", 0) and torch.is_grad_enabled():
        # Taken before DiT. Keep only this scalar graph until the span backward.
        head.layout_loss = cell_objective(
            (prepared[1].float() - goal).square(), head.cell_weight, head.cell_floor
        ).mean()
    clean = head.endpoint(prepared, state, t)
    error = (clean - goal).square()
    if getattr(head, "cell_weight", 0):
        head.last_grid_mse = error.detach().mean()
        error = cell_objective(error, head.cell_weight, head.cell_floor)
    return error, clean


def install_refinement(net):
    head = net.visual.head
    head.core = RefineDiT(head.core.memory)
    head.rollout_training = True
    net.wave_head = WaveHead()
    net.audio_out = AudioSlots(net.audio_out.idx)
    net.fusion.sound = AudioSlots(net.fusion.sound.idx)
