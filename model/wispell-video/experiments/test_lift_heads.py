import unittest

import torch
from torch import nn

from lift_heads import lift_pair, LiftReader
from refinement_heads import RefineDiT


class LiftTests(unittest.TestCase):
    def test_anchor_has_no_temporal_pooling(self):
        r, w = lift_pair(torch.eye(256))
        torch.testing.assert_close(r @ w, torch.eye(256))
        self.assertTrue((r.view(256, 4, 256).abs().sum(2).count_nonzero(1) <= 2).all())
        z = torch.randn(4, 256)
        y = (w[:, :24] @ (r[:24] @ z.flatten())).view(4, 256)
        torch.testing.assert_close(y[:, :3], z[:, :3])
        torch.testing.assert_close(y[:, 3:15], z[1:2, 3:15].expand(4, -1))
        torch.testing.assert_close(y[:, 15:], torch.zeros_like(y[:, 15:]))

    def test_fixed_budget_and_no_cross_sample_signal(self):
        m = LiftReader()
        for fn in (m, m.image_in):
            z = torch.randn(2, 7, 12, 256, requires_grad=True)
            code = fn(z)
            self.assertEqual(code.shape, (2, 4096))
            loss = code[0].square().mean()
            inputs = (z, fn.context.adapt[0].weight, fn.context.adapt[-1].weight)
            g, a, b = torch.autograd.grad(loss, inputs)
            self.assertEqual(g[1].count_nonzero(), 0)
            self.assertGreater(min(g[0].norm(), a.norm(), b.norm()), 0)

    def test_motion_enters_only_through_ffn(self):
        m = RefineDiT(nn.Identity())
        m.motion = nn.Linear(256, 256, bias=False)
        m.blocks = m.blocks[:1]
        prev = torch.randn(1, 2, 3, 1024)
        raw = torch.randn(1, 4096)
        ctx = m.prepare(raw, [prev], memory=())
        torch.testing.assert_close(ctx[1], prev[..., -256:])
        x = torch.randn_like(prev)
        noise = torch.randn_like(x)

        def run(z):
            return m(ctx, z, noise, torch.zeros(1))

        y = run(x)
        (g,) = torch.autograd.grad(y.square().mean(), (m.motion.weight,))
        self.assertGreater(g.norm(), 0)
        hook = m.entry.register_forward_hook(lambda m, a, y: torch.zeros_like(y))
        try:
            torch.testing.assert_close(run(x), run(-x))
        finally:
            hook.remove()
