from types import SimpleNamespace
import torch
import unittest
from consistent_sound import match_slots
from micro_media import MicroMedia
from refinement_heads import AudioSlots, WaveHead
from still_and_sound import PatchAudioReconstructor


class SoundConstraint(unittest.TestCase):
    def test_constraint_gradients(self):
        torch.manual_seed(67)
        a = torch.linalg.qr(torch.randn(125, 64)).Q.T.contiguous().requires_grad_()
        w = torch.randn(2, 8000, requires_grad=True)
        z = torch.randn(2, 2, 2048, requires_grad=True)
        prediction = match_slots(w, z, a)
        residual = prediction.view(2, -1, 125) @ a.T - z.view(2, -1, 64)
        self.assertLess(residual.abs().max(), 1e-4)
        g = torch.autograd.grad(prediction[0, :4000].square().sum(), (a, w, z))
        self.assertTrue(all(t.norm() > 0 and torch.isfinite(t).all() for t in g))
        self.assertEqual(g[1][1].count_nonzero(), 0)
        self.assertEqual(g[1][0, 4000:].count_nonzero(), 0)
        self.assertEqual(g[2][0, 1].count_nonzero(), 0)

    def test_rank_deficient_and_malformed(self):
        signal = torch.randn(1, 4000)
        z = torch.zeros(1, 1, 2048)
        a = torch.zeros(64, 125)
        torch.testing.assert_close(match_slots(signal, z, a), signal)
        with self.assertRaises(ValueError):
            match_slots(signal, z[:, :, :-1], a)

    def test_uses_only_condition_and_live_params(self):
        net = SimpleNamespace(
            match_sound=True,
            sound=PatchAudioReconstructor(),
            wave_head=WaveHead(),
            audio_out=AudioSlots(torch.arange(2048)),
        )
        code = torch.randn(2, 4096, requires_grad=True)
        p = MicroMedia.reconstruct_music(net, None, block_condition=code)[0]
        other = MicroMedia.reconstruct_music(
            net, torch.randn(1, 8000), block_condition=code
        )[0]
        torch.testing.assert_close(p, other)
        g = torch.autograd.grad(
            p.square().mean(),
            (
                net.sound.analysis.weight,
                net.sound.synthesis.weight,
                net.wave_head.output.weight,
                code,
            ),
        )
        self.assertTrue(all(t.norm() > 0 and torch.isfinite(t).all() for t in g))
        self.assertEqual(g[-1][:, 2048:].count_nonzero(), 0)
