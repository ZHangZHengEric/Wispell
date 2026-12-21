"""A normalized RGB distortion for one aligned video or a one-frame image."""

import torch
from torch.nn import functional as F


def power_mean(residual, mask=None):
    values = residual if mask is None else residual[mask]
    return values.abs().pow(1.5).mean()


def frame_tail_square(residual, mask=None):
    """Half full-frame RGB MSE, half mean MSE of its worst 1% of valid pixels."""
    # Zero before squaring so padding can contain NaNs without contaminating gradients.
    if mask is not None:
        residual = residual.masked_fill(~mask, 0)
    errors = residual.square().mean(1).flatten(1)

    def aggregate(rows):
        k = (rows.shape[-1] + 99) // 100
        worst = rows.topk(k, dim=-1, sorted=False).values
        return (rows.mean(-1) + worst.mean(-1)).mean() * 0.5

    if mask is None:
        return aggregate(errors)
    valid = mask[:, 0].flatten(1)
    frames = [aggregate(row[keep]) for row, keep in zip(errors, valid) if keep.any()]
    return torch.stack(frames).mean()


def picture_loss(prediction, target, *, valid=None, clip_ids=None, tail=False):
    """T,C,H,W tensors. Exclude missing pixels and edges across different clips."""
    if (
        prediction.shape != target.shape
        or prediction.ndim != 4
        or not prediction.numel()
    ):
        raise ValueError("expected matching nonempty T,C,H,W tensors")
    dtype = (
        torch.float64
        if torch.float64 in (prediction.dtype, target.dtype)
        else torch.float32
    )
    e = prediction.to(dtype) - target.to(dtype)
    if valid is not None:
        if (
            valid.dtype != torch.bool
            or valid.shape != (e.shape[0], *e.shape[-2:])
            or not valid.any()
        ):
            raise ValueError("valid must select at least one pixel in T,H,W")
        valid = valid.unsqueeze(1).expand_as(e)
    if clip_ids is not None and clip_ids.shape != (e.shape[0],):
        raise ValueError("clip_ids must contain one identifier per frame")
    aggregate = frame_tail_square if tail else power_mean
    terms = [aggregate(e, valid)]
    for axis in (-1, -2, 0):
        n = e.shape[axis] - 1
        if n == 0:
            continue
        mask = None
        if valid is not None:
            mask = valid.narrow(axis, 0, n) & valid.narrow(axis, 1, n)
        if axis == 0 and clip_ids is not None:
            same = (clip_ids[1:] == clip_ids[:-1])[:, None, None, None]
            mask = same.expand_as(e[1:]) if mask is None else mask & same
        if mask is not None and not mask.any():
            continue
        diff = e.diff(dim=axis) * 0.5
        terms.append(aggregate(diff, mask))
    return torch.stack(terms).mean()


def block_picture_loss(e, before, after, block_count, *, tail=False):
    """Uniform block estimator of the full clip objective and its shared-parameter gradient.

    Neighbor residuals use current model predictions, detached on the opposite side.
    Split each crossing edge's scalar evenly, but propagate its full local derivative.
    """
    count = e.shape[0]
    if count < 2 or min(e.shape[-2:]) < 2 or block_count < 1:
        raise ValueError(
            "the block estimator expects video blocks with at least two frames, rows and columns"
        )
    aggregate = frame_tail_square if tail else power_mean
    temporal = (count - 1) * aggregate(e.diff(dim=0) * 0.5)
    for local, neighbor in ((e[:1], before), (e[-1:], after)):
        if neighbor is not None:
            seam = aggregate((local - neighbor.detach()) * 0.5)
            temporal = temporal + seam - 0.5 * seam.detach()
    return (
        aggregate(e)
        + aggregate(e.diff(dim=-1) * 0.5)
        + aggregate(e.diff(dim=-2) * 0.5)
        + temporal / (count - 1 / block_count)
    ) / 4


def sttd_chunk(residual, frame_count, edge_count):
    """Contribution of consecutive frames to Spatiotemporal Tail Distortion.

    The denominators cover the training pack. Neighbouring chunks from the
    same clip must additionally contribute their shared temporal edge.
    """
    n = len(residual)
    spatial = (
        frame_tail_square(residual)
        + frame_tail_square(residual.diff(dim=-1) * 0.5)
        + frame_tail_square(residual.diff(dim=-2) * 0.5)
    )
    temporal = frame_tail_square(residual.diff(dim=0) * 0.5)
    return 0.25 * (spatial * (n / frame_count) + temporal * ((n - 1) / edge_count))


def sttd_seam(left, right, edge_count):
    """Contribution of one temporal edge between consecutive chunks of one clip."""
    return frame_tail_square((right - left) * 0.5) * (0.25 / edge_count)


MS_STTD_SCALES = (0, 2, 4)  # 0 denotes the original RGB observations.


def contrast_view(e, width):
    """Signed adjacent strip means in RGB, horizontal and vertical, at unit stride."""
    if width == 0:
        return e
    x = F.pad(e, (width, width - 1, 0, 0), mode="replicate")
    y = F.pad(e, (0, 0, width, width - 1), mode="replicate")
    x = F.avg_pool2d(x, (1, width), stride=1)
    y = F.avg_pool2d(y, (width, 1), stride=1)
    return torch.cat(
        (x[..., width:] - x[..., :-width], y[:, :, width:] - y[:, :, :-width]), dim=1
    )


def ms_sttd_chunk(e, frame_count, edge_count):
    return torch.stack(
        [
            sttd_chunk(contrast_view(e, s), frame_count, edge_count)
            for s in MS_STTD_SCALES
        ]
    ).mean()


def ms_sttd_seam(left, right, edge_count):
    # Temporal difference commutes with all three linear spatial transforms.
    diff = (right - left) * 0.5
    return torch.stack(
        [frame_tail_square(contrast_view(diff, s)) for s in MS_STTD_SCALES]
    ).mean() * (0.25 / edge_count)


LPIPS_WEIGHT = 0.05


def joint_picture_loss(distortion, lpips_distance):
    """Combine aligned RGB/gradient distortion and full-frame SqueezeNet LPIPS v0.1.

    Both arguments are means over the same frames, or contributions to those
    means with the same pack normalization. The perceptual network is fixed.
    """
    return distortion + LPIPS_WEIGHT * lpips_distance


def ms_sttd_image(residual):
    """B,C,H,W independent images. Apply video's spatial terms at each scale."""
    losses = []
    for width in MS_STTD_SCALES:
        view = contrast_view(residual.float(), width)
        terms = [frame_tail_square(view)]
        for axis in (-1, -2):
            if view.size(axis) > 1:
                terms.append(frame_tail_square(view.diff(dim=axis) * 0.5))
        losses.append(torch.stack(terms).mean())
    return torch.stack(losses).mean()
