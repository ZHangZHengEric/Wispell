from collections import defaultdict
import unittest

import torch
from aligned_heads import (
    LocalEndpoint,
    PackedAV,
    PackSound,
    SoundMap,
    motion_basis,
    temporal_matrix,
)
from audit_head_paths import left_inverse
from probe_temporal_budget import project
from probe_temporal_detail import compare, summarize


class AlignedTests(unittest.TestCase):
    def test_native_grid_and_gradients(self):
        head = LocalEndpoint()
        for frames in (1, 4):
            x = torch.randn(2, 3, 5, frames * 256, requires_grad=True) * 0.08
            d = torch.zeros_like(x, requires_grad=True)
            y = head(x, d)
            torch.testing.assert_close(y, x)
            a, b = torch.autograd.grad(y.square().mean(), (x, d))
            self.assertTrue(a.norm() > 0 and b.norm() > 0)
            self.assertTrue(torch.isfinite(b).all())

    def test_music_and_av_slots(self):
        idx = torch.arange(4096).reshape(128, 32)[:, 16:].reshape(-1)
        v = torch.randn(4, 4096, requires_grad=True)
        x = torch.randn(4, 2048, requires_grad=True)
        av = PackedAV(idx)
        music = SoundMap(idx)
        mix = av(v, x)
        self.assertEqual(mix.size(), v.size())
        torch.testing.assert_close(music(PackSound()(x)), x)
        torch.testing.assert_close(av.sound(mix), x)
        torch.testing.assert_close(
            av.picture(mix).view(4, 128, 32)[:, :, :16], v.view(4, 128, 32)[:, :, :16]
        )
        loss = av.sound(mix).square().mean()
        loss.backward()
        self.assertEqual(v.grad.count_nonzero(), 0)
        self.assertGreater(x.grad.norm(), 0)
        self.assertGreater(av.sound.correction.weight.grad.norm(), 0)

    def test_full_column_rank_inverse(self):
        w = torch.randn(64, 24)
        torch.testing.assert_close(
            left_inverse(w) @ w, torch.eye(24), atol=1e-5, rtol=1e-5
        )

    def test_temporal_projection(self):
        m = temporal_matrix((8, 4, 2, 2))
        torch.testing.assert_close(m @ m.T, torch.eye(16))
        mean = temporal_matrix((16, 0, 0, 0))
        x = torch.randn(2, 8, 16, 1024)
        z = x.unflatten(-1, (4, 256))
        expected = torch.zeros_like(z)
        expected[..., :16] = z[..., :16].mean(-2, keepdim=True)
        eye = torch.eye(128)
        y = project(x, mean, eye, eye)
        torch.testing.assert_close(y, expected.flatten(-2))
        y = project(x, m, eye, eye)
        torch.testing.assert_close(project(y, m, eye, eye), y)

    def test_nested_motion_budgets(self):
        b = motion_basis()
        torch.testing.assert_close(b @ b.T, torch.eye(256))
        for n, allocation in [(16, (8, 4, 2, 2)), (32, (16, 8, 4, 4))]:
            m = temporal_matrix(allocation)
            torch.testing.assert_close(b[:n].T @ b[:n], m.T @ m)

    def test_temporal_metric(self):
        stats = defaultdict(float)
        x = torch.arange(4.0).view(1, 4, 1)
        compare(stats, "still", x, x.mean(1, keepdim=True).expand_as(x))
        compare(stats, "half", x, x * 0.5 + 10)
        scores = summarize(stats)
        self.assertAlmostEqual(scores["still/detail_snr"], 0.0)
        self.assertAlmostEqual(scores["half/cos"], 1.0)
        self.assertAlmostEqual(scores["half/detail_snr"], 6.0206, places=4)
