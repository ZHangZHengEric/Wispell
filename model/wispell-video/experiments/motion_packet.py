"""Reference motion path for observed, silent, 192x108 four-frame blocks."""

import torch
from torch import nn


class MotionPacket(nn.Module):
    """One 2048-wide position. The discrete top-k addresses are not differentiable."""

    trunk_gain = 0.05
    dit_gain = 0.05

    def __init__(self, basis):
        super().__init__()
        if basis.shape != (256, 107):
            raise ValueError("expected 107 projection directions per selected cell")
        self.register_buffer("basis", basis.detach().clone())

    def encode(self, delta):
        if delta.shape[1:] != (7, 12, 1024):
            raise ValueError("expected 7x12 grid, four frames with 256 channels each")
        d = delta.unflatten(-1, (4, 256)).permute(0, 3, 1, 2, 4).flatten(2, 3)
        # Sort addresses so the receiver can recover the same order from a mask.
        ix = d.float().square().sum(-1).topk(4).indices.sort(-1).values
        mask = torch.zeros_like(d[..., 0]).scatter_(-1, ix, 1.0)
        codes = d.gather(2, ix[..., None].expand(-1, -1, -1, 256)) @ self.basis
        return torch.cat((mask, codes.flatten(2)), 2).flatten(1).float()

    def decode(self, token):
        if token.ndim != 2 or token.shape[1] != 2048:
            raise ValueError("expected one 2048-wide token per block")
        t = token.unflatten(1, (4, 512))
        ix = t[:, :, :84].topk(4).indices.sort(-1).values
        values = t[:, :, 84:].unflatten(-1, (4, 107)) @ self.basis.T
        return (
            t.new_zeros(len(t), 4, 84, 256)
            .scatter_(2, ix[..., None].expand_as(values), values.float())
            .transpose(1, 2)
            .reshape(-1, 7, 12, 1024)
        )

    @staticmethod
    def mix_velocity(base, noise, velocity, gain=dit_gain):
        return base - noise + gain * (velocity + noise - base)

    def forward(self, current, previous, trunk, types, gain=trunk_gain):
        """Return the trunk condition and decoded grid prior, never raw target features."""
        anchor = previous[..., -256:].repeat(1, 1, 1, 4)
        token = self.encode(current - anchor)
        hidden = token + gain * (trunk(token, types) - token)
        return hidden, anchor + self.decode(hidden)
