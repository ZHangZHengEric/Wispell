"""Experimental replacement for the paired temporal projections in learned_media.

At 7x12, dense() keeps 24 full planes and 32 entries of one more plane.
Interleave [A,A,A,D1,D2,D3] so every difference covers the full image.
"""
import torch
from torch import nn
from learned_media import LearnedMedia


def components(x):
    return torch.cat((x.mean(-2, keepdim=True), x.diff(dim=-2)), -2)


def compose(x):
    offsets = torch.cat((torch.zeros_like(x[..., :1, :]), x[..., 1:, :]), -2).cumsum(-2)
    return x[..., :1, :] + (offsets - offsets.mean(-2, keepdim=True))


def plane_indices():
    # 130 + 42 + 42 + 42 = 256 available planes before spatial packing.
    ids = []
    for i in range(42):
        ids.extend((3 * i, 3 * i + 1, 3 * i + 2, 256 + i, 512 + i, 768 + i))
    return torch.tensor(ids + [126, 127, 128, 129])


class Factorized(nn.Module):
    def __init__(self, layer, *, inverse):
        super().__init__()
        self.inverse = inverse
        self.register_buffer("indices", plane_indices(), persistent=False)
        # Use exactly the same random perturbations as the baseline projections.
        self.weight = layer.weight
        with torch.no_grad():
            eye = torch.eye(256)
            if inverse:
                w = self.weight.view(4, 256, 256)
            else:
                w = self.weight.view(256, 4, 256).transpose(0, 1)
                w.add_(eye * 0.75)

    def forward(self, x):
        if self.inverse:
            selected = x.new_zeros(*x.shape[:-1], 1024).index_copy_(-1, self.indices, x)
            modes = selected.unflatten(-1, (4, 256))
            w = self.weight.reshape(4, 256, 256)
            y = torch.einsum("...fc,fdc->...fd", modes, w)
            return compose(y.float()).flatten(-2)
        modes = components(x.float().unflatten(-1, (4, 256)))
        w = self.weight.reshape(256, 4, 256).transpose(0, 1)
        y = torch.einsum("...fc,fdc->...fd", modes, w)
        return y.flatten(-2).index_select(-1, self.indices)


class DeltaMedia(LearnedMedia):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compress = Factorized(self.compress, inverse=False)
        self.visual.head.expand = Factorized(self.visual.head.expand, inverse=True)
