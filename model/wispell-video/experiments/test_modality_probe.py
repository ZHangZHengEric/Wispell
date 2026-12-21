"""Exercise modality splitting, gradient observation and endpoint conditioning on CPU."""

import unittest
from types import SimpleNamespace
import torch
from torch import nn
from compare_dit_gain import SpatialEndpoint
from modality_probe import contributions, probe


class ModalityTests(unittest.TestCase):
    def test_wave_preprocessor_receives_audio_route_and_preserves_direct_grad(self):
        from cross_route import route

        def projection():
            return nn.Linear(1, 1, bias=False)

        net = SimpleNamespace(
            compress=projection(),
            visual=SimpleNamespace(analysis=nn.Parameter(torch.ones(1, 1))),
            sound=SimpleNamespace(analysis=projection()),
            wave_encoder=projection(),
        )
        params = [
            net.compress.weight,
            net.visual.analysis,
            net.sound.analysis.weight,
            net.wave_encoder.weight,
        ]
        for param in params:
            param.grad = torch.full_like(param, 7.0)
        h = sum(params)
        route(net, h, torch.full_like(h, 5.0), torch.full_like(h, 3.0), 0.1)
        for param, value in zip(params, [9.3, 9.3, 10.2, 10.2], strict=True):
            torch.testing.assert_close(param.grad, torch.full_like(param, value))

    def test_audio_and_picture_split(self):
        tags = torch.tensor([0, 1, 2, 3, 2])
        full = torch.arange(20).reshape(5, 4).float()
        audio = torch.zeros_like(full)
        audio[tags == 2] = 2
        audio[tags == 3] = full[tags == 3]
        parts = dict(contributions(full, audio, tags))
        torch.testing.assert_close(sum(parts.values()), full)
        torch.testing.assert_close(parts["av_picture"][2], full[2] - 2)
        self.assertEqual(parts["music"][3, 0], 12)
        self.assertEqual(parts["av_audio"][3, 0], 0)

    def test_probe_does_not_accumulate(self):
        proj = nn.Linear(2, 2, bias=False)
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=proj))
        trunk = SimpleNamespace(body=SimpleNamespace(layers=[layer]))
        x = torch.ones(2, 2)
        h = proj(x)
        g = torch.tensor([[1.0, 1.0], [-2.0, -2.0]])
        out = probe(trunk, h, g, torch.zeros_like(g), torch.tensor([0, 3]))
        self.assertAlmostEqual(out["mix/cos_image_music"], -1.0)
        self.assertAlmostEqual(out["mix/joint_image"], -1.0)
        self.assertIsNone(proj.weight.grad)
        h.backward(g)
        torch.testing.assert_close(proj.weight.grad, g.T @ x)

    def test_spatial_path_has_no_direct_output(self):
        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = nn.Conv2d(256, 1, 2, 2, bias=False)
                nn.init.ones_(self.patch.weight)

            def forward(self, ctx, state, t, seed):
                assert seed.count_nonzero() == 0
                return ctx[1].mean() * torch.ones_like(state)

        field = SpatialEndpoint.__new__(SpatialEndpoint)
        nn.Module.__init__(field)
        field.core = Head()
        z = torch.ones(2, 2, 2, 256, requires_grad=True)
        y = field.endpoint(
            ((None, torch.zeros(2, 1, 1, 1)), z), torch.zeros_like(z), torch.zeros(2)
        )
        torch.testing.assert_close(y, torch.full_like(z, 1024))
        y.mean().backward()
        self.assertTrue((z.grad != 0).all())
        nn.init.zeros_(field.core.patch.weight)
        y = field.endpoint(
            ((None, torch.zeros(2, 1, 1, 1)), z), torch.zeros_like(z), torch.zeros(2)
        )
        self.assertEqual(y.count_nonzero(), 0)
