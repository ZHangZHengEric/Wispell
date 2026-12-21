import unittest
import torch
from structured_media import (
    motion,
    restore_motion,
    spatial_basis,
    dense,
    restore,
    AVAdapter,
    AV_AUDIO,
)
from spectral_packet import dct, idct, SpectralSound


class Structures(unittest.TestCase):
    def test_image(self):
        q = spatial_basis().flatten(1)
        torch.testing.assert_close(q @ q.T, torch.eye(256), atol=1e-5, rtol=1e-5)
        for h, w in ((7, 12), (12, 7), (12, 12), (36, 64)):
            x = torch.zeros(2, h, w, 256)
            x[..., 0] = 1
            v = dense(x, 2048)
            self.assertEqual(v.shape, (2, 2048))
            torch.testing.assert_close(restore(v, h, w), x)

    def test_motion(self):
        prev = torch.rand(2, 7, 12, 1024)
        curr = prev.clone()
        for i in range(4):
            curr[:, i, 11 - i, i * 256] += 1
        v = motion(curr, prev)[:, :511]
        torch.testing.assert_close(restore_motion(v, prev), curr)

    def test_sound(self):
        x = torch.randn(2, 8000)
        torch.testing.assert_close(idct(dct(x)), x, atol=3e-6, rtol=1e-5)
        model = SpectralSound()
        for width in (AV_AUDIO, 2048):
            for inp in (x, x * 0):
                v = model.encode_blocks(inp, width)
                self.assertEqual(v.shape, (2, 2, width))
                y = model.decode_blocks(v)
                self.assertTrue(torch.isfinite(y).all())
                self.assertLessEqual(float(y.detach().norm()), float(inp.norm()))
                y.square().mean().backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.norm()), 0)

    def test_av(self):
        m = AVAdapter()
        v = torch.rand(2, 2048)
        a = torch.rand(2, AV_AUDIO)
        h = m(v, a)
        self.assertEqual(h.shape, v.shape)
        torch.testing.assert_close(m.sound(h), a)
        torch.testing.assert_close(m.picture(h)[:, :512], v[:, :512])
