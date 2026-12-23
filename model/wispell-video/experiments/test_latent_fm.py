import unittest

import torch

from train_omni_v2 import (
    backward_latent,
    backward_terms,
    Config,
    OmniV2,
    latent_flow,
    stratified_times,
)


class LatentFlow(unittest.TestCase):
    def test_two_mixed_draws(self):
        torch.manual_seed(1981)
        t = stratified_times(100000, 2, "cpu", 0.1)
        self.assertTrue(((t < 0.5).sum(0) == 1).all())
        self.assertTrue(((t > 0) & (t < 1)).all())
        for row in t:
            self.assertAlmostEqual(row.mean().item(), 0.5, delta=0.005)
            self.assertAlmostEqual(
                (row < 0.1).float().mean().item(), 0.0226, delta=0.002
            )
            self.assertAlmostEqual(
                (row > 0.9).float().mean().item(), 0.0226, delta=0.002
            )

    def test_strata(self):
        t = stratified_times(64, 4, "cpu")
        bins = (torch.special.ndtr(torch.logit(t)) * 4).long().sort(0).values
        torch.testing.assert_close(bins, torch.arange(4)[:, None].expand(4, 64))

    def test_matches_independent_calls(self):
        torch.manual_seed(18)
        net = OmniV2(
            Config(
                width=64,
                read=32,
                queries=3,
                read_layers=2,
                dit=32,
                depth=2,
                audio=32,
                layerwise_condition=True,
            )
        )
        for n, f, draws in [(1, 1, 2), (3, 4, 2), (1, 1, 4), (3, 4, 4)]:
            c = torch.randn(n, 64, requires_grad=True)
            z = torch.randn(n, f, 2, 2, 256, requires_grad=True)
            history = [] if f == 1 else [torch.randn(1, 1, 2, 3, 256)]
            t = stratified_times(n, draws, "cpu", 0.1 if draws == 2 else 0.0)
            noise = torch.randn(draws, *z.shape)
            loss, end, err = latent_flow(net.dit, c, z, history, t, noise)
            ref = [net.flow(c, z, history, t=ti, noise=e) for ti, e in zip(t, noise)]
            target = torch.stack([r[0] for r in ref]).mean()
            torch.testing.assert_close(loss, target)
            torch.testing.assert_close(end, ref[0][1])
            torch.testing.assert_close(
                err, (torch.stack([r[1] for r in ref]) - z).square().mean()
            )
            params = (c, *net.dit.parameters())
            a, b = [
                torch.autograd.grad(obj, params, allow_unused=True)
                for obj in (loss, target)
            ]
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-4)
            self.assertFalse(end.requires_grad)

            net.zero_grad(set_to_none=True)
            code = c * 1.0
            fm, pred, error, grad = backward_latent(
                net.dit, code, z, history, t, noise, 0.25
            )
            zero = c.new_zeros(())
            backward_terms(
                [fm / 8, zero, code.sum() * 0.5, zero, zero],
                2,
                (params, (), ()),
                (code, grad),
            )
            torch.testing.assert_close(pred, end)
            torch.testing.assert_close(fm, loss)
            torch.testing.assert_close(error, err)
            for p, g in zip(params, a):
                if g is not None:
                    expect = g * 0.25 + (1.0 if p is c else 0.0)
                    torch.testing.assert_close(p.grad, expect, atol=1e-5, rtol=1e-4)
