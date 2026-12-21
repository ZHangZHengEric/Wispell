import unittest
from types import SimpleNamespace

import torch
from torch import nn

from causal_heads import NextBlock, combine, guard_step, prefix_inputs, split_items, S


class PrefixSum(nn.Module):
    def forward(self, inputs_embeds, use_cache):
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class CausalTests(unittest.TestCase):
    def test_future_and_other_sources_cannot_change_past(self):
        trunk = SimpleNamespace(
            body=PrefixSum(),
            modality=nn.Embedding(4, 4096),
            input_rms=torch.tensor(0.2),
        )
        predictor = NextBlock(trunk)
        a = torch.randn(3, 4096)
        b = torch.randn(2, 4096)
        tags = torch.ones(3, dtype=torch.long)
        x, y = predictor([(a, tags), (b, tags[:2])])
        a[-1].neg_()
        u, v = predictor([(a, tags), (-b, tags[:2])])
        torch.testing.assert_close(x[:-1], u[:-1])
        self.assertFalse(torch.equal(x[-1], u[-1]))
        self.assertFalse(torch.equal(y, v))

    def test_current_label_excluded(self):
        x = torch.randn(5, 4, 16, 32, 3)
        w = torch.randn(1, 4 * S)
        mask = torch.ones_like(w, dtype=torch.bool)
        _, px, pw, pm = prefix_inputs("video", (x, (), w, mask))
        self.assertTrue(torch.equal(px, x[:4]))
        self.assertTrue(torch.equal(pw, w[:, : 3 * S]))
        self.assertTrue(torch.equal(pm, mask[:, : 3 * S]))

    def test_images_and_singletons_never_predicted_across_sources(self):
        items = [
            (k, {}, 0, n, None, torch.ones(1, n * S, dtype=torch.bool))
            for k, n in [
                ("image", 1),
                ("video", 1),
                ("music", 4),
                ("video", 4),
                ("music", 4),
                ("video", 4),
            ]
        ]
        a, f = split_items(items, 2)
        self.assertEqual(a, [0, 1, 2, 3])
        self.assertEqual(f, [4, 5])

    def test_correction_after_optimizer_momentum(self):
        p = nn.Parameter(torch.zeros(2))
        heads = {"head": [p]}
        anchors = {"head": [torch.tensor([1.0, 0.0])]}
        p.grad = torch.tensor([-10.0, 2.0])
        stats = combine(heads, anchors)
        self.assertLess(stats["head/cosine"], 0)
        self.assertAlmostEqual(float(p.grad[0]), 1)
        self.assertTrue(0 < p.grad[1] <= 0.5)
        before = {"head": [torch.zeros_like(p)]}
        with torch.no_grad():
            p.copy_(torch.tensor([1.0, 2.0]))
        stats = guard_step(heads, anchors, before)
        self.assertLess(stats["head/descent_before"], 0)
        self.assertGreater(stats["head/descent_after"], 0)
        self.assertEqual(p[1], 2)
