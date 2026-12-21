"""FP32 per-row CE reductions over BF16 pretraining logits."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ce(logits, targets, buf, out, upstream, V: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, V)
    pos = row * V + i
    target = tl.load(targets + row)
    x = tl.load(logits + pos).to(tl.float32)
    if BACKWARD:
        lse = tl.load(buf + row)
        scale = tl.load(upstream)
        grad = (tl.exp(x - lse) - (i == target).to(tl.float32)) * scale
        tl.store(out + pos, tl.where(target == -100, 0.0, grad))
    else:
        hi = tl.max(x, axis=0)
        lse = hi + tl.log(tl.sum(tl.exp(x - hi), axis=0))
        y = tl.load(
            logits + row * V + target, mask=(target >= 0) & (target < V), other=0.0
        ).to(tl.float32)
        tl.store(buf + row, lse)
        tl.store(
            out + row,
            tl.where(
                target == -100,
                0.0,
                tl.where((target >= 0) & (target < V), lse - y, float("nan")),
            ),
        )


class _CrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        buf = torch.empty(targets.numel(), device=logits.device, dtype=torch.float32)
        loss = torch.empty_like(buf)
        _ce[(buf.numel(),)](
            logits, targets, buf, loss, loss, logits.shape[-1], False, num_warps=8
        )
        ctx.save_for_backward(logits, targets, buf)
        return loss.sum()

    @staticmethod
    def backward(ctx, upstream):
        logits, targets, buf = ctx.saved_tensors
        grad = torch.empty_like(logits)
        _ce[(buf.numel(),)](
            logits, targets, buf, grad, upstream, logits.shape[-1], True, num_warps=8
        )
        return grad, None


def row_ce(logits, labels, num_items_in_batch=None):
    if (
        not logits.is_cuda
        or logits.shape[-1] != 16384
        or logits.shape[:-1] != labels.shape
    ):
        raise ValueError("Expected packed CUDA logits and matching labels")
    targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    if targets.device != logits.device or targets.dtype != torch.long:
        raise ValueError("Expected local int64 labels")
    if num_items_in_batch is None:
        num_items_in_batch = targets.ne(-100).sum()
    return _CrossEntropySum.apply(logits.contiguous(), targets) / num_items_in_batch
