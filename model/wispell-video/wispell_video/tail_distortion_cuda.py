"""FP32 CUDA implementation of STTD's per-plane mean / worst-one-percent term."""

import torch
import triton
import triton.language as tl


@triton.jit
def _errors(
    X,
    E,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    AXIS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    oh: tl.constexpr = H - (AXIS == 2)
    ow: tl.constexpr = W - (AXIS == 3)
    stride: tl.constexpr = C * H * W if AXIS == 1 else W if AXIS == 2 else 1
    valid = p < oh * ow
    offset = t * C * H * W + (p // ow) * W + p % ow
    square = tl.full((BLOCK,), 0.0, tl.float32)
    for c in tl.static_range(C):
        base = X + offset + c * H * W
        v = tl.load(base, valid, other=0.0)
        if AXIS != 0:
            v = (tl.load(base + stride, valid, other=0.0) - v) * 0.5
        square += v * v
    tl.store(E + t * oh * ow + p, square / C, valid)


@triton.jit
def _derivative(
    X,
    MASK,
    SCALE,
    OUT,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    AXIS: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    c = tl.program_id(2)
    valid = p < H * W
    y, x = p // W, p % W
    oh: tl.constexpr = H - (AXIS == 2)
    ow: tl.constexpr = W - (AXIS == 3)
    nt = T - (AXIS == 1)
    n: tl.constexpr = oh * ow
    edge = t * n + y * ow + x
    base = X + ((t * C + c) * H * W + p)
    v = tl.load(base, valid, other=0.0)
    if AXIS == 0:
        selected = tl.load(MASK + edge, valid, other=0).to(tl.float32)
        g = v * (1.0 / n + selected / K)
    else:
        stride: tl.constexpr = C * H * W if AXIS == 1 else W if AXIS == 2 else 1
        prev_edge: tl.constexpr = n if AXIS == 1 else ow if AXIS == 2 else 1
        after = valid & (t < nt) & (y < oh) & (x < ow)
        before = valid & ((t > 0) if AXIS == 1 else (y > 0) if AXIS == 2 else (x > 0))
        tail_after = tl.load(MASK + edge, after, other=0).to(tl.float32)
        tail_before = tl.load(MASK + edge - prev_edge, before, other=0).to(tl.float32)
        following = tl.load(base + stride, after, other=0.0)
        previous = tl.load(base - stride, before, other=0.0)
        g = 0.25 * (
            tl.where(after, (v - following) * (1.0 / n + tail_after / K), 0.0)
            + tl.where(before, (v - previous) * (1.0 / n + tail_before / K), 0.0)
        )
    scale = tl.load(SCALE) / (nt * C)
    tl.store(OUT + (t * C + c) * H * W + p, g * scale, valid)


class _Tail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, axis):
        t, c, h, w = residual.shape
        nt = t - (axis == 1)
        n = (h - (axis == 2)) * (w - (axis == 3))
        k = (n + 99) // 100
        errors = residual.new_empty((nt, n))
        _errors[(triton.cdiv(n, 256), nt)](
            residual, errors, t, c, h, w, axis, 256, enable_fp_fusion=False
        )
        worst, indices = errors.topk(k, dim=-1, sorted=False)
        ctx.save_for_backward(residual, indices)
        ctx.axis = axis
        ctx.n = n
        return (errors.mean(-1) + worst.mean(-1)).mean() * 0.5

    @staticmethod
    def backward(ctx, scale):
        residual, indices = ctx.saved_tensors
        t, c, h, w = residual.shape
        selected = torch.zeros(
            (len(indices), ctx.n), dtype=torch.uint8, device=residual.device
        )
        selected.scatter_(1, indices, 1)
        gradient = torch.empty_like(residual)
        _derivative[(triton.cdiv(h * w, 256), t, c)](
            residual,
            selected,
            scale,
            gradient,
            t,
            c,
            h,
            w,
            ctx.axis,
            indices.shape[-1],
            256,
            enable_fp_fusion=False,
        )
        return gradient, None


def sttd_cuda_chunk(e, frame_count, edge_count):
    """Match sttd_chunk for contiguous per-scale observations with valid edges."""
    e = e.contiguous()
    n = len(e)
    spatial = _Tail.apply(e, 0) + _Tail.apply(e, 3) + _Tail.apply(e, 2)
    temporal = _Tail.apply(e, 1)
    return 0.25 * (spatial * (n / frame_count) + temporal * ((n - 1) / edge_count))


@triton.jit
def _contrast(
    X,
    Y,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t, c = tl.program_id(1), tl.program_id(2)
    row, col = p // W, p % W
    valid = p < H * W
    src = X + (t * C + c) * H * W
    left = tl.full((BLOCK,), 0.0, tl.float32)
    right = tl.full((BLOCK,), 0.0, tl.float32)
    up = tl.full((BLOCK,), 0.0, tl.float32)
    down = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(S):
        left += tl.load(src + row * W + tl.maximum(col + i - S, 0), valid, other=0.0)
        right += tl.load(src + row * W + tl.minimum(col + i, W - 1), valid, other=0.0)
        up += tl.load(src + tl.maximum(row + i - S, 0) * W + col, valid, other=0.0)
        down += tl.load(src + tl.minimum(row + i, H - 1) * W + col, valid, other=0.0)
    dst = Y + (t * 2 * C + c) * H * W + p
    tl.store(dst, (right - left) / S, valid)
    tl.store(dst + C * H * W, (down - up) / S, valid)


@triton.jit
def _strip_weight(j, size: tl.constexpr, d: tl.constexpr, s: tl.constexpr):
    # Adjoint of replicate padding: all taps clamped to an endpoint contribute.
    if size == 1:
        return tl.full(j.shape, 0, tl.int32)
    ordinary: tl.constexpr = 1 if d <= 0 else -1
    left: tl.constexpr = (1 if d == 0 else 0) - min(s, s - d + 1)
    right: tl.constexpr = s + d
    return tl.where(j == 0, left, tl.where(j == size - 1, right, ordinary))


@triton.jit
def _contrast_backward(
    G,
    OUT,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t, c = tl.program_id(1), tl.program_id(2)
    row, col = p // W, p % W
    valid = p < H * W
    src = G + (t * 2 * C + c) * H * W + p
    result = tl.full((BLOCK,), 0.0, tl.float32)
    for d in tl.static_range(1 - S, S + 1):
        gx = tl.load(src + d, valid & (col + d >= 0) & (col + d < W), other=0.0)
        gy = tl.load(
            src + C * H * W + d * W, valid & (row + d >= 0) & (row + d < H), other=0.0
        )
        result += gx * _strip_weight(col, W, d, S) + gy * _strip_weight(row, H, d, S)
    tl.store(OUT + (t * C + c) * H * W + p, result / S, valid)


class _Contrast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, width):
        t, c, h, w = e.shape
        out = e.new_empty((t, 2 * c, h, w))
        _contrast[(triton.cdiv(h * w, 256), t, c)](e, out, c, h, w, width, 256)
        ctx.width = width
        return out

    @staticmethod
    def backward(ctx, grad):
        t, cc, h, w = grad.shape
        c = cc // 2
        out = grad.new_empty((t, c, h, w))
        _contrast_backward[(triton.cdiv(h * w, 256), t, c)](
            grad.contiguous(), out, c, h, w, ctx.width, 256
        )
        return out, None


def ms_sttd_cuda_chunk(residual, frame_count, edge_count):
    from .picture_loss import MS_STTD_SCALES

    e = residual.contiguous()
    terms = [
        sttd_cuda_chunk(_Contrast.apply(e, s) if s else e, frame_count, edge_count)
        for s in MS_STTD_SCALES
    ]
    return torch.stack(terms).mean()


def ms_sttd_cuda_seam(left, right, edge_count):
    from .picture_loss import MS_STTD_SCALES

    e = ((right - left) * 0.5).contiguous()
    terms = [_Tail.apply(_Contrast.apply(e, s) if s else e, 0) for s in MS_STTD_SCALES]
    return torch.stack(terms).mean() * (0.25 / edge_count)
