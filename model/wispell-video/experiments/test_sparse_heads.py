import unittest

import torch
from sparse_heads import encode_pairs, decode_pairs, PairReader, PairWriter, PairAV


class PairTests(unittest.TestCase):
    def test_budget_and_independent_roundtrip(self):
        for h, w in [(2, 2), (7, 12), (12, 12)]:
            x = torch.zeros(2, h, w, 256)
            x[0, 0, 0] = torch.arange(1, 257) / 256
            x[1, -1, -1] = -torch.arange(1, 257) / 256
            code = encode_pairs(x)
            self.assertEqual(code.shape, (2, 4096))
            y = decode_pairs(code.bfloat16(), h, w)
            torch.testing.assert_close(x, y)
            half = code.view(2, 128, 32)[:, :, :16]
            av = PairAV()(half).reshape(2, 4096)
            torch.testing.assert_close(decode_pairs(av, h, w), x)

    def test_rank_and_no_untransmitted_values(self):
        torch.manual_seed(43)
        for h, w in [(7, 12), (12, 12)]:
            x = torch.randn(2, h, w, 256, requires_grad=True)
            code = encode_pairs(x)
            halves = code.unflatten(-1, (128, 32))
            y = decode_pairs(code, h, w)
            av = decode_pairs(PairAV()(halves[..., :16]).flatten(1), h, w)
            self.assertEqual(y.count_nonzero(), 4096)
            self.assertEqual(av.count_nonzero(), 2048)
            torch.testing.assert_close(y[y != 0], x[y != 0])
            torch.testing.assert_close(av[av != 0], y[av != 0])
            av.sum().backward()
            torch.testing.assert_close(x.grad, (av != 0).float())
            self.assertEqual(
                decode_pairs(torch.zeros_like(code), h, w).count_nonzero(), 0
            )

    def test_end_to_end_gradient(self):
        m = PairReader()
        writer = PairWriter()
        mix = PairAV()
        x = torch.randn(2, 7, 12, 256, requires_grad=True)
        code = m(x).unflatten(-1, (128, 32))
        y = writer(mix(code[..., :16]).flatten(1), 7, 12)
        g = torch.autograd.grad(
            y[0].square().mean(),
            (x, m.proj.weight, m.context.adapt[0].weight, writer.proj.weight, mix.gain),
        )
        self.assertTrue(all(t.norm() > 0 for t in g))
        self.assertEqual(g[0][1].count_nonzero(), 0)
        img = m.image_in(x)
        img.square().mean().backward()
        self.assertGreater(m.image_in.weight.grad.norm(), 0)
