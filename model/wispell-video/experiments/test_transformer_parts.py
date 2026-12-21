import unittest
import numpy as np
import torch
from audit_transformer_parts import contributions, enabled, routed
from head_factorial_models import DiTBlock


class Attribution(unittest.TestCase):
    def test_interaction(self):
        scores = np.array([2 * (m & 1) + 6 * ((m & 3) == 3) for m in range(16)])
        values = contributions(scores)
        self.assertAlmostEqual(values["space"], 5.0)
        self.assertAlmostEqual(values["time"], 3.0)
        self.assertEqual(values["history"], 0.0)
        self.assertEqual(values["ffn"], 0.0)

    def test_paths_and_cleanup(self):
        block = DiTBlock(64, 128, False)
        x = torch.randn(1, 1, 3, 4, 64)
        t = torch.zeros(1, 2, 64)
        ref = block(x, t, None)
        with enabled([block], 0):
            torch.testing.assert_close(block(x, t, None), x)
        with enabled([block], 8):
            torch.testing.assert_close(block(x, t, None), x + block.ffn(block.norm(x)))
        torch.testing.assert_close(block(x, t, None), ref)

    def test_query_mask_keeps_learned_values(self):
        block = DiTBlock(64, 128, False)
        core = torch.nn.Module()
        core.blocks = torch.nn.ModuleList([block])
        x = torch.randn(2, 8, 64)
        baseline = block.space(x)
        values = block.space.qkv(x).chunk(3, -1)[2]
        expected = block.space.out(values.mean(1, keepdim=True).expand_as(x))
        with routed(core, "position_only"):
            torch.testing.assert_close(block.space(x), expected)
        with routed(core, "off"):
            self.assertEqual(block.space(x).count_nonzero(), 0)
        torch.testing.assert_close(block.space(x), baseline)
