import unittest

import torch
from torch import nn

from train_omni_v2 import backward_terms, gradient_groups


class CodecRouting(unittest.TestCase):
    def test_reconstruction(self):
        torch.manual_seed(91)
        net = nn.Module()
        net.visual, net.audio, net.head = (nn.Linear(4, 4) for _ in range(3))
        main, visual, audio = groups = gradient_groups(net)
        x = torch.randn(3, 4)
        for selected in (True, False):
            net.zero_grad(set_to_none=True)
            v, a = net.visual(x), net.audio(x)
            h = net.head(v + a)
            terms = [h.square().mean(), net.visual(h).square().mean(),
                     net.audio(h).abs().mean(), net.visual(v).square().mean(),
                     net.audio(a).abs().mean()]
            if not selected:
                terms[3:] = [x.new_zeros(()) for _ in range(2)]
            expected = torch.autograd.grad(2 * sum(terms[:3]), main, retain_graph=True)
            if selected:
                expected += torch.autograd.grad(2 * sum(terms[3:]), visual + audio, retain_graph=True)
            backward_terms(terms, 2, groups)
            for param, grad in zip(main + visual + audio, expected):
                torch.testing.assert_close(param.grad, grad)
                self.assertGreater(grad.norm().item(), 0)
            if not selected:
                self.assertTrue(all(p.grad is None for p in visual + audio))


class NormalizedReconstruction(unittest.TestCase):
    def setUp(self):
        from wispell_video.omni_v2 import Config, OmniV2
        torch.manual_seed(34)
        self.net = OmniV2(Config(width=64, read=32, queries=3, read_layers=2,
                                 dit=32, depth=2, audio=32, normalized_reconstruction=True))

    def test_scale_and_direct_decode(self):
        m = self.net
        m.latent_power.copy_(torch.tensor([0.25, 0.0625]))
        pixels = torch.rand(2, 1, 3, 32, 32)
        wave = torch.randn(1, 4000)
        wave = torch.cat([wave, wave * 0.1])
        c, z, a = m.encode(pixels, wave)
        torch.testing.assert_close(z, m.visual.encode(pixels) * 2)
        torch.testing.assert_close(m.encode(pixels)[0], m.reader(z))
        torch.testing.assert_close(m.decode(z, (32, 32)), m.visual.decode(z, (32, 32)))
        torch.testing.assert_close(a, m.audio.encode(wave) * 4)
        torch.testing.assert_close(a[1], a[0] * 0.1)
        m.update_power(torch.tensor([[8., 2.], [0., 0.]]))
        torch.testing.assert_close(m.latent_power, torch.tensor([0.265, 0.0625]))
        m.update_power(torch.tensor([[0., 0.], [8., 2.]]))
        old = m.latent_power.clone()
        m.eval()
        m.update_power(torch.ones(2, 2) * torch.tensor([9., 1.]))
        torch.testing.assert_close(old, m.latent_power)
        from copy import deepcopy
        restored = deepcopy(m)
        restored.latent_power.zero_()
        restored.load_state_dict(m.state_dict())
        torch.testing.assert_close(restored.latent_power, old)

    def test_endpoint_velocity_and_clipping(self):
        from train_omni_v2 import clip_groups, clip_modules
        m = self.net
        c,z,_ = m.encode(torch.rand(3, 1, 3, 32, 32))
        loss, end = m.flow(c, z, one_jump=True, t=torch.tensor([0., 0.5, 0.99]))
        torch.testing.assert_close(loss, (end-z.detach()).square().mean())
        loss.backward()
        self.assertGreater(m.reader.input.weight.grad.norm().item(), 0)
        self.assertGreater(m.dit.out[-1].weight.grad.norm().item(), 0)
        m.zero_grad(set_to_none=True)
        groups = clip_groups(m)
        for key, ps in groups.items():
            p = ps[0]
            p.grad = torch.zeros_like(p)
            p.grad.flatten()[0] = 12 if key == "dit" else 0.25
        clip_modules(groups, {}, "cpu")
        for key, ps in groups.items():
            self.assertAlmostEqual(ps[0].grad.norm().item(), 1 if key == "dit" else 0.25, places=5)

    def test_native_codec_is_independent_of_both_scales(self):
        from dataclasses import replace
        from wispell_video.omni_v2 import OmniV2
        m = OmniV2(replace(self.net.config, native_codec=True))
        pixels, wave = torch.rand(2, 4, 3, 32, 32), torch.randn(2, 4000)
        params = tuple(m.visual.parameters()) + tuple(m.audio.parameters())
        reference = None
        for scales in ((0.25, 1.), (0.153, 0.11)):
            m.latent_power.copy_(torch.tensor(scales).square())
            _, z, a, v0, a0 = m.encode(pixels, wave, return_native=True)
            torch.testing.assert_close(z, m.visual_grid(pixels))
            torch.testing.assert_close(a, m.audio_grid(wave))
            v, w = m.visual.decode(v0, (32, 32)), m.audio.decode(a0)
            torch.testing.assert_close(m.decode(z, (32, 32)), v)
            torch.testing.assert_close(m.decode_audio(a), w)
            loss = (v - pixels).square().mean() + (w - wave).abs().mean()
            grads = torch.autograd.grad(loss, params)
            if reference is not None:
                torch.testing.assert_close((v, w, grads), reference, rtol=0, atol=0)
            reference = (v, w, grads)
            pred_v, pred_a = z.detach().requires_grad_(), a.detach().requires_grad_()
            (m.decode(pred_v, (32, 32)).sum() + m.decode_audio(pred_a).sum()).backward()
            for pred in (pred_v, pred_a):
                self.assertGreater(pred.grad.norm().item(), 0)
