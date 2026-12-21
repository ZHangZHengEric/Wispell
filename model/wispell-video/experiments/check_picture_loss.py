"""Numerical properties of the distortion and the blockwise training estimator."""

import torch
from wispell_video.picture_loss import (
    block_picture_loss,
    frame_tail_square,
    sttd_chunk,
    sttd_seam,
    picture_loss,
    contrast_view,
    ms_sttd_chunk,
    ms_sttd_seam,
    MS_STTD_SCALES,
)


def check(tail):
    def loss(x, y, **kw):
        return picture_loss(x, y, tail=tail, **kw)

    power = 2 if tail else 1.5

    def distance(x, y):
        return loss(x, y).pow(1 / power)

    torch.manual_seed(71)
    for shape in [
        (1, 3, 1, 1),
        (1, 3, 1, 9),
        (1, 3, 7, 1),
        (1, 3, 7, 9),
        (5, 1, 1, 1),
        (5, 3, 11, 7),
    ]:
        x, y, z = [torch.rand(shape, dtype=torch.double) for _ in range(3)]
        assert loss(x, x).item() == 0 and loss(x, y).item() > 0
        torch.testing.assert_close(loss(x, y), loss(y, x))
        torch.testing.assert_close(loss(10 * x, 10 * y), 10**power * loss(x, y))
        assert distance(x, z) <= distance(x, y) + distance(y, z) + 1e-12
    x = torch.zeros(7, 3, 5, 9, dtype=torch.double)
    x[2:, 0, 1, 2] = 0.6
    x[4:, 0, 1, 2] = 0
    y = torch.zeros_like(x)
    valid = torch.ones(7, 5, 9, dtype=torch.bool)
    valid[:, 1, 2] = False
    assert loss(x, y, valid=valid) == 0
    valid[3, 1, 2] = True
    assert loss(x, y, valid=valid) > 0
    ids = torch.tensor([0, 0, 1, 1])
    x = torch.zeros(4, 1, 1, 1, dtype=torch.double)
    x[2:] = 1
    torch.testing.assert_close(loss(x, x * 0, clip_ids=ids), x.new_tensor(0.25))
    assert loss(x, x * 0) > loss(x, x * 0, clip_ids=ids)
    clean = torch.zeros(5, 3, 8, 8, dtype=torch.double)
    clean[2:, 0, 1, 2] = 0.5
    prediction = clean.clone()
    prediction[1, 0, 1, 2] = 0.5
    assert loss(prediction, clean) > 0
    # Colour errors with equal channel-mean luminance must remain visible.
    assert loss(clean, clean.roll(1, 1)) > 0
    valid = torch.ones(5, 8, 8, dtype=torch.bool)
    valid[0] = False
    valid[:, 0] = False
    padded = prediction.masked_fill(~valid[:, None], float("nan")).requires_grad_()
    masked = loss(padded, clean, valid=valid)
    assert masked.isfinite() and torch.autograd.grad(masked, padded)[0].isfinite().all()
    if tail:
        two_errors = torch.zeros(1, 1, 1, 100, dtype=torch.double)
        two_errors[..., 0] = 20 / 255
        two_errors[..., 1] = 2 / 255
        two_errors.requires_grad_()
        derivative = torch.autograd.grad(frame_tail_square(two_errors), two_errors)[
            0
        ].flatten()
        torch.testing.assert_close(
            derivative[0] / derivative[1], derivative.new_tensor(1010)
        )
    e = torch.randn(12, 3, 5, 7, dtype=torch.double, requires_grad=True)
    direct = loss(e, torch.zeros_like(e))
    parts = e.split(4)
    full = torch.stack(
        [
            block_picture_loss(
                v,
                parts[i - 1][-1:] if i else None,
                parts[i + 1][:1] if i + 1 < len(parts) else None,
                len(parts),
                tail=tail,
            )
            for i, v in enumerate(parts)
        ]
    ).mean()
    torch.testing.assert_close(full, direct)
    g = torch.autograd.grad(direct, e)[0]
    torch.testing.assert_close(torch.autograd.grad(full, e)[0], g)
    if tail:
        # Even with uneven chunks and separate clips, the pack's loss and both
        # sides of each seam have the exact full-sequence derivatives.
        groups = e.split([3, 5, 4])
        ids = torch.tensor([0] * 8 + [1] * 4)
        pack = sum(sttd_chunk(x, len(e), len(e) - 2) for x in groups)
        pack += sttd_seam(groups[0][-1:], groups[1][:1], len(e) - 2)
        ref = loss(e, torch.zeros_like(e), clip_ids=ids)
        # The clip-aware objective averages over all valid temporal planes.
        torch.testing.assert_close(pack, ref)
        torch.testing.assert_close(
            torch.autograd.grad(pack, e)[0], torch.autograd.grad(ref, e)[0]
        )
        # Independent full-clip reference with the transform on each side.
        gt = torch.randn_like(e)
        ms_ref = torch.stack(
            [
                loss(contrast_view(e + gt, s), contrast_view(gt, s), clip_ids=ids)
                for s in MS_STTD_SCALES
            ]
        ).mean()
        ms_pack = sum(ms_sttd_chunk(x, len(e), len(e) - 2) for x in groups)
        ms_pack += ms_sttd_seam(groups[0][-1:], groups[1][:1], len(e) - 2)
        torch.testing.assert_close(ms_pack, ms_ref)
        torch.testing.assert_close(
            torch.autograd.grad(ms_pack, e)[0], torch.autograd.grad(ms_ref, e)[0]
        )
        print("MS-STTD full and packed values and gradients agree")
    ix = e.abs().argmax()
    assert g.flatten()[ix] * e.flatten()[ix] > 0
    assert torch.autograd.gradcheck(
        lambda q: loss(q, torch.zeros_like(q)), (e[:2, :, :2, :2],)
    )
    print(
        "Identity, symmetry, homogeneity, triangle inequality, masks, disjoint clips, "
        "degenerate axes, seam values and parameter gradients passed."
    )


def check_cuda():
    from wispell_video.tail_distortion_cuda import ms_sttd_cuda_chunk, ms_sttd_cuda_seam

    torch.manual_seed(71)
    for shape in [(5, 3, 15, 19), (4, 3, 18, 31), (12, 3, 576, 1024)]:
        e = torch.randn(shape, device="cuda", requires_grad=True)
        reference = ms_sttd_chunk(e, 512, 509)
        candidate = ms_sttd_cuda_chunk(e, 512, 509)
        for actual, expected in (
            (candidate, reference),
            (ms_sttd_cuda_seam(e[:1], e[-1:], 509), ms_sttd_seam(e[:1], e[-1:], 509)),
        ):
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-9)
            grad = torch.autograd.grad(actual, e)[0]
            expected_grad = torch.autograd.grad(expected, e)[0]
            assert (grad - expected_grad).norm() <= 0.002 * expected_grad.norm()
    print("CUDA MS-STTD values and derivatives agree with eager for chunks and seams.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    for variant in (False, True):
        check(variant)
    if args.cuda:
        check_cuda()
