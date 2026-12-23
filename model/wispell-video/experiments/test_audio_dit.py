import unittest
import torch

from train_omni_v2 import Config, OmniV2, backward_terms, gradient_groups, stratified_times
from wispell_video.audio_dit import reconstruction_flow, velocity, sample_reconstruction, sample_next


class AudioFlowTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.net = OmniV2(Config(width=64, read=32, queries=3, read_layers=2,
                                 dit=32, depth=2, audio=32, normalized_reconstruction=True,
                                 native_codec=True, audio_dit=True))

    def test_history_order_validity_and_tiling(self):
        sound = self.net.sound
        h = torch.randn(35, 64)
        z = torch.randn(35, 32, 64)
        past = torch.randn(3, 32, 64)
        slots = torch.ones(38, 32, dtype=torch.bool)
        slots[1] = False
        slots[4, 6:] = False
        noise = torch.randn_like(z)
        t = torch.rand(35)
        with torch.no_grad():
            v = velocity(sound, h, noise, t, z, past=past, slots=slots)
            changed = torch.cat([past, z])
            changed[~slots] = 1e3
            changed[35:] = -123
            other = velocity(sound, h, noise, t, changed[3:], past=changed[:3], slots=slots)
            torch.testing.assert_close(v[:33], other[:33])
            self.assertFalse(torch.equal(v[33:], other[33:]))
            rev = velocity(sound, h, noise, t, z, past=past.flip(0), slots=slots)
            self.assertFalse(torch.allclose(rev[0], v[0]))
            suffix = velocity(sound, h[32:], noise[32:], t[32:], z[32:],
                              past=torch.cat([past, z[:32]]), slots=slots)
            torch.testing.assert_close(v[32:], suffix, atol=1e-5, rtol=1e-5)

    def test_loss_mask_and_codec_isolation(self):
        net = self.net
        wave = torch.randn(3, 4000)
        valid = torch.ones_like(wave, dtype=torch.bool)
        valid[-1] = False
        code, _, z = net.encode(wave=wave, valid=valid)
        t = stratified_times(3, 2, 'cpu', 0.1)
        eps = torch.randn(2, *z.shape)
        slots = valid.view(3, 32, 125).any(-1)

        def compute(e):
            return reconstruction_flow(net.sound, code, z, None, valid, slots, t, e, 8000)[0]

        loss = compute(eps)
        alt = eps.clone()
        alt[:, -1] = 3
        torch.testing.assert_close(loss, compute(alt))
        separate = [reconstruction_flow(net.sound, code, z, None, valid, slots, u, e, 8000)[0]
                    for u, e in zip(t.split(1), eps.split(1))]
        torch.testing.assert_close(loss, sum(separate)/2)
        zero = loss.new_zeros(())
        backward_terms([zero, zero, loss, zero, zero], 1, gradient_groups(net))
        self.assertTrue(all(p.grad is None for p in net.audio.parameters()))
        for p in [net.sound.compress.weight, net.sound.flow.input_proj.weight,
                  net.sound.flow.layers[-1].condition.weight]:
            self.assertGreater(p.grad.norm().item(), 0)

    def test_sampler_parity_and_reload(self):
        net = self.net
        restored = OmniV2(net.config)
        restored.load_state_dict(net.state_dict(), strict=True)
        h = torch.randn(3, 64)
        z = torch.randn(3, 32, 64)
        noise = torch.randn_like(z)
        y = sample_reconstruction(net.sound, h, z, None, None, noise, steps=2)
        for j in range(3):
            one = sample_next(restored.sound, h[j:j+1], z[:j], noise[j:j+1], steps=2)
            torch.testing.assert_close(y[j:j+1], one, rtol=1e-5, atol=1e-5)
