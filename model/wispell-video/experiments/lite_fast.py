"""Same-order optimizer batches, concurrent matching shapes and independent histories."""
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F

from codec_parallel import parallel_step
from wispell_video.picture_loss import frame_tail_square, contrast_view, MS_STTD_SCALES


def native_norm(self, x):
    with torch.autocast('cuda', enabled=False):
        return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


def enable_native(model):
    for layer in model.modules():
        if isinstance(layer, nn.GroupNorm):
            layer.forward = native_norm.__get__(layer)


def batch_dist(residual):
    b, f = residual.shape[:2]
    terms = []
    for scale in MS_STTD_SCALES:
        v = contrast_view(residual.flatten(0,1), scale)
        temporal = v.unflatten(0, (b,f)).diff(dim=1).flatten(0,1)
        terms.append((frame_tail_square(v) + frame_tail_square(v.diff(dim=-1)*.5)
                      + frame_tail_square(v.diff(dim=-2)*.5) + frame_tail_square(temporal*.5))*.25)
    return torch.stack(terms).mean()


def fast_step(model, metric, batch, cap=3500000):
    hist = Counter()
    loss, logs = parallel_step(model, metric, batch, hist, cap)
    logs['train/parallel_mean'] = sum(n*k for n,k in hist.items())/sum(hist.values())
    logs['train/parallel_max'] = max(hist)
    return loss, logs
