import unittest

import torch

from learned_media import JointCode, AdaptiveTrunk


class LearnedMediaTest(unittest.TestCase):
    def test_both_inputs_and_both_readers_use_whole_code(self):
        torch.manual_seed(1981)
        net = JointCode(width=32)
        v = torch.randn(4, 32, requires_grad=True)
        a = torch.randn_like(v, requires_grad=True)
        code = net(v, a)
        self.assertEqual(code.shape, (4, 32))
        for reader in (net.picture, net.sound):
            loss = reader(code).square().mean()
            for grad in torch.autograd.grad(loss, (v, a, code), retain_graph=True):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue((grad.abs().sum(0) > 0).all())
        for col in net.encode.weight.chunk(2, 1):
            self.assertTrue((col.abs().sum(1) > 0).all())

    def test_trunk_causal_and_resets(self):
        torch.manual_seed(1981)
        net = AdaptiveTrunk(attention_residuals=True).eval()
        x = torch.randn(4, 2048, requires_grad=True)
        m = torch.tensor([2, 0, 3, 1])
        y = net(x, m)
        y[1].sum().backward()
        self.assertTrue(x.grad[0].norm() > 0)
        self.assertFalse(x.grad[2:].any())
        self.assertTrue(net.gate.weight.grad.norm() > 0)
        with torch.no_grad():
            local = net(x[2:], m[2:])
            fresh, _ = net.forward_cached(x[2:], m[2:], None, 0)
            torch.testing.assert_close(local, fresh)
