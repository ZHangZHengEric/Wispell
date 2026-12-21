import unittest
import torch

from audit_attention_locality import spatial_stats
from head_factorial_models import DiTBlock
from refinement_heads import NeighbourBias


class LocalityTests(unittest.TestCase):
    def test_uniform_and_directional(self):
        x = torch.zeros(2, 7 * 12, 3 * 512)
        unit = spatial_stats(x, 7, 12)
        torch.testing.assert_close(unit[:, 1:3], torch.ones(8, 2))
        torch.testing.assert_close(unit[:, 3], torch.zeros(8))
        bias = NeighbourBias()(7, 12)
        self.assertEqual(bias.shape, (8, 84, 84))
        y = spatial_stats(x, 7, 12, bias)
        torch.testing.assert_close(y[-1], unit[-1])
        self.assertTrue((y[:5, 1] > 6).all())
        self.assertEqual(bias[:5, 25].argmax(-1).tolist(), [25, 24, 26, 13, 37])
        self.assertEqual(bias[1, 24].argmax().item(), 24)

    def test_only_changes_attention_logits(self):
        block = DiTBlock(512, 1024, False)
        x = torch.randn(2, 1, 3, 4, 512, requires_grad=True)
        t = torch.zeros(2, 2, 512)
        base = block(x, t, None)
        bias = NeighbourBias()(3, 4)
        torch.testing.assert_close(base, block(x, t, None, spatial_bias=0 * bias))
        y = block(x, t, None, spatial_bias=bias)
        self.assertGreater((base - y).norm(), 0)
        g, qkv = torch.autograd.grad(y[0].square().sum(), (x, block.space.qkv.weight))
        self.assertEqual(g[1].count_nonzero(), 0)
        self.assertTrue(all(a.norm() > 0 for a in qkv.chunk(3)))
