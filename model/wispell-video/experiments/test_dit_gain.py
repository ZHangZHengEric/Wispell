import unittest
import torch
from torch import nn
from compare_dit_gain import GainField, VelocityField


class Constant(nn.Module):
    def forward(self, ctx, state, t, noise):
        assert not noise.any()
        return ctx


def field(cls):
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.core = Constant()
    return model


class GainTests(unittest.TestCase):
    def test_gain_and_gradient(self):
        m = field(GainField)
        m.gain = nn.Parameter(torch.tensor(0.05))
        x = torch.ones(2, 1, 1, 1)
        result = m.sample_endpoint_flow((x, x), -x)
        torch.testing.assert_close(result, x * 1.05)
        result.sum().backward()
        torch.testing.assert_close(m.gain.grad, torch.tensor(2.0))

    def test_velocity(self):
        m = field(VelocityField)
        eps = torch.randn(2, 3, 4, 5)
        target = torch.randn_like(eps)
        prepared = (target - eps, None)
        c = torch.zeros(2, dtype=torch.long)
        err, clean = m.endpoint_loss(
            prepared, eps, torch.tensor([0.1, 0.8]), target, c, False
        )
        torch.testing.assert_close(err, torch.zeros_like(err))
        torch.testing.assert_close(clean, target)
        torch.testing.assert_close(m.sample_endpoint_flow(prepared, eps), target)
        self.assertEqual(c.tolist(), [1, 2])
