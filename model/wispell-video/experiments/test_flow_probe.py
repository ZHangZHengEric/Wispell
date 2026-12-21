import unittest

import torch
from torch import nn

from eval_flow_probe import solve
from train_flow_probe import prepare


class FakeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(256, 1, 2, stride=2, bias=False)
        self.times = []

    def forward(self, ctx, state, t, noise):
        self.times.append(t[0].item())
        return ctx[0].expand_as(state)


class FakeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = FakeCore()

    def prepare_image(self, h, height, width):
        return (
            h,
            h.new_zeros(len(h), 1, height // 2, width // 2),
            None,
            None,
            h,
        ), h.new_ones(len(h), height, width, 256)


class FlowProbeTests(unittest.TestCase):
    def test_one_call_per_step(self):
        x = torch.randn(2, 2, 2, 256)
        z = torch.randn_like(x)
        for n in (1, 2, 4, 8, 16, 32):
            for arm, pred in [("C", z), ("D", z - x), ("E", z - x), ("B", (z - 1) * 5)]:
                head = FakeHead()
                y = solve(head, ((pred,), torch.ones_like(z)), arm, x, n)
                torch.testing.assert_close(y, z, atol=1e-5, rtol=1e-5)
                self.assertEqual(head.core.times, [i / n for i in range(n)])

    def test_spatial_injection_preserves_raw_condition(self):
        head = FakeHead()
        nn.init.ones_(head.core.patch.weight)
        data = {"h": torch.rand(2, 4096), "z": torch.zeros(2, 4, 6, 256)}
        for arm in ("A", "B", "C", "D", "E"):
            ctx, _ = prepare(head, data, arm)
            self.assertIs(ctx[-1], data["h"])
            self.assertEqual(ctx[1].mean().item(), 1024 if arm in ("C", "D") else 0)
