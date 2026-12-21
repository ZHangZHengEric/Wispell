import unittest

import torch

from aligned_heads import PackedAV
from rank_condition import (
    RankAV,
    RankReader,
    RankWriter,
    CoefficientEvidence,
    allocation,
    receive,
    send,
)
from head_factorial_models import DiTBlock
from sparse_heads import PairReader, PairWriter, group_count


class RankConditionTests(unittest.TestCase):
    def test_evidence_only_reaches_the_output_through_the_ffn(self):
        block = DiTBlock(512, 1024, False)
        block.evidence = CoefficientEvidence()
        for frames in (1, 4):
            x = torch.randn(2, frames, 2, 3, 512)
            t = torch.zeros(2, 2, 512)
            z = torch.randn(2, 2, 3, 256, requires_grad=True)
            v = block(x, t, None, evidence=z)
            params = block.evidence.image if frames == 1 else block.evidence.video
            grad, weight = torch.autograd.grad(v[0].square().mean(), (z, params.weight))
            self.assertGreater(grad[0].norm(), 0)
            self.assertEqual(grad[1].count_nonzero(), 0)
            self.assertGreater(weight.norm(), 0)
            self.assertTrue(torch.isfinite(grad).all())
            hook = block.ffn.register_forward_hook(lambda m, a, b: torch.zeros_like(b))
            try:
                torch.testing.assert_close(
                    block(x, t, None, evidence=z),
                    block(x, t, None, evidence=-z),
                    atol=0,
                    rtol=0,
                )
            finally:
                hook.remove()

    def test_mixed_wires_and_gradient(self):
        x = torch.randn(2, 8, 12, 256, requires_grad=True)
        present = torch.tensor([True, False])
        reader = RankReader(PairReader())
        writer = RankWriter(PairWriter())
        fusion = PackedAV(torch.arange(4096).view(128, 32)[:, 16:].flatten())
        fusion.expand = RankAV()
        audio = torch.randn(2, 2048)
        all_visual = reader(x, present)
        raw = torch.where(present[:, None], fusion(all_visual, audio), all_visual)
        self.assertEqual(raw.shape, (2, 4096))
        torch.testing.assert_close(fusion.sound(raw)[0], audio[0])
        visual = torch.where(present[:, None], fusion.picture(raw), raw)
        self.assertEqual(visual[0, -1], -1)
        self.assertGreaterEqual(visual[1, -1], -0.25)
        y = writer(visual, 8, 12)
        dense = reader.proj(reader.context(x))
        for i, width in enumerate([2048, 4096]):
            code = send(dense[i : i + 1], width).bfloat16()
            expected = receive(code, 8, 12)
            torch.testing.assert_close(y[i], expected[0])
        image = receive(reader.image_in(x), 8, 12)
        (image.square().mean() + y.square().mean()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for m in (reader, writer):
            for param in m.parameters():
                self.assertGreater(param.grad.norm(), 0)

    def test_fixed_budget_no_extra_metadata_or_cross_block_gradient(self):
        for h, w in [(8, 12), (12, 12)]:
            groups = group_count(h * w)
            for width in (2048, 4096):
                strong, runs = allocation(width // groups)
                x = torch.randn(2, h, w, 256, requires_grad=True)
                code = send(x, width)
                self.assertEqual(code.shape, (2, width))
                y = receive(code.bfloat16(), h, w)
                self.assertEqual(y.count_nonzero(), 2 * groups * (strong + sum(runs)))
                self.assertTrue((y * x >= 0).all())
                g = torch.autograd.grad(y[0].square().mean(), x)[0]
                self.assertEqual(g[1].count_nonzero(), 0)
                self.assertTrue(torch.isfinite(g).all())
                self.assertEqual(g[0].count_nonzero(), y[0].count_nonzero())

    def test_zero_padding_and_extreme_addresses(self):
        x = torch.zeros(2, 7, 9, 256)
        x[0, 0, 0, 255] = -0.125
        x[0, 0, 0, 0] = 0.0625
        for width in (2048, 4096):
            y = receive(send(x, width).bfloat16(), 7, 9)
            torch.testing.assert_close(x, y, atol=0, rtol=0)
