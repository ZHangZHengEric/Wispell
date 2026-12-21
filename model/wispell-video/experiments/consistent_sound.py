"""Decode continuous sound coordinates with a differentiable data constraint."""

import torch


def match_slots(wave, slots, analysis, inverse=None):
    """Keep predicted samples as close as possible to the learned measurements.

    Each 125-sample vector is analyzed by the same 64 x 125 matrix. The training
    path solves a damped 64 x 64 system in float32 without detaching the matrix,
    codes or waveform. The optional exact inverse is for the offline audit only.
    """
    if analysis.shape != (64, 125) or wave.ndim != 2 or wave.shape[-1] % 4000:
        raise ValueError("expected the 125-to-64 codec and complete sound blocks")
    if slots.shape != (len(wave), wave.shape[1] // 4000, 2048):
        raise ValueError("expected 2048 sound coordinates per block")
    with torch.autocast(wave.device.type, enabled=False):
        a = analysis.float()
        x = wave.float().reshape(-1, 125)
        measured = slots.float().reshape(-1, 64)
        residual = measured - x @ a.T
        if inverse is None:
            gram = a @ a.T + 1e-5 * torch.eye(64, device=a.device)
            # The ridge makes this positive definite, even at rank loss.
            # No host synchronization per training span.
            inverse = torch.linalg.solve_ex(gram, a, check_errors=False).result.T
        return (x + residual @ inverse.float().T).reshape_as(wave)
