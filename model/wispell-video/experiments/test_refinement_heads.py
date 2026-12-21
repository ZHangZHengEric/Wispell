import unittest

import torch
from torch import nn

from refinement_heads import (
    WaveHead,
    RefineDiT,
    rollout_loss,
    cell_objective,
    state_features,
)


class RefinementTests(unittest.TestCase):
    def test_local_control_matches_bypassed_transformer_and_trains(self):
        torch.manual_seed(157)
        m = RefineDiT(nn.Linear(2, 2))
        m.motion = nn.Linear(256, 256, bias=False)
        h = torch.randn(1, 4096)
        t = torch.tensor([0.42])
        prev = torch.randn(1, 2, 3, 1024)
        inputs = []
        for frames in (1, 4):
            grid = torch.randn(1, 2, 3, 256 * frames) * 0.08
            inputs.append((grid, torch.randn_like(grid), t))
        from audit_all_sources import SkipTransformer

        blocks = m.blocks
        m.blocks = nn.ModuleList(SkipTransformer() for _ in blocks)
        with torch.no_grad():
            image = m((None, h), *inputs[0])
            video = m((None, prev[..., -256:], h), *inputs[1])
        m.blocks = blocks
        m.remove_transformer()
        self.assertIsNone(m.memory)
        self.assertFalse(list(m.blocks.parameters()))
        actual_image = m(m.prepare_image(h, 2, 3, [prev[..., :256]]), *inputs[0])
        actual_video = m(m.prepare(h, [prev]), *inputs[1])
        torch.testing.assert_close(actual_image, image, rtol=0, atol=0)
        torch.testing.assert_close(actual_video, video, rtol=0, atol=0)
        (actual_image.square().mean() + actual_video.square().mean()).backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(p.grad.norm(), 0, name)

    def test_centered_state_retains_only_noise_and_innovation(self):
        z = torch.randn(3, 2, 3, 1024)
        d = torch.randn_like(z)
        layout = torch.randn_like(z) * 0.08
        t = torch.tensor([0.0, 0.5, 1.0])
        u = t[:, None, None, None]
        state = torch.lerp(z * 0.008, layout + d * 0.008, u)
        y = state_features(state, layout, t, 0.008)
        torch.testing.assert_close(y[0], z[0])
        torch.testing.assert_close(y[1], (z[1] + d[1]) / 2**0.5)
        torch.testing.assert_close(y[2], d[2])
        self.assertEqual(
            state_features(u * layout, layout, t, 0.008).count_nonzero(), 0
        )

    def test_centering_does_not_weaken_first_call(self):
        m = RefineDiT(nn.Identity())
        m.blocks = m.blocks[:1]
        h = torch.randn(1, 4096)
        grid = torch.randn(1, 3, 4, 256) * 0.08
        z = torch.randn_like(grid)
        t = torch.zeros(1)
        base = m((None, h), grid, z * 0.08, t)
        m.innovation_std = 0.008
        torch.testing.assert_close(m((None, h), grid, z * 0.008, t), base)

    def test_cell_objective_never_cancels_opposite_frames(self):
        x = torch.tensor([0.0, 0.005, -0.005, 0.05], requires_grad=True)
        err = x[:, None].expand(-1, 256).flatten().square()
        loss = cell_objective(err, 2.0, 0.001)
        self.assertEqual(loss.shape, (4,))
        self.assertAlmostEqual(loss[0].item(), 0, places=8)
        torch.testing.assert_close(loss[1], loss[2])
        torch.testing.assert_close(cell_objective(err, 0, 0.001).mean(), err.mean())
        (g,) = torch.autograd.grad(loss.sum(), x)
        self.assertEqual(float(g[0]), 0)
        self.assertGreater(g[1], 0)
        self.assertAlmostEqual(float(g[1]), -float(g[2]))
        self.assertTrue(torch.isfinite(g).all())
        self.assertLess(g[3] / g[1], 1.1)

    def test_wave_head_is_trainable_and_block_local(self):
        torch.manual_seed(93)
        m = WaveHead()
        x = torch.randn(1, 8000, requires_grad=True)
        p = m(x)
        self.assertEqual(p.shape, x.shape)
        g, w = torch.autograd.grad(
            p[:, :4000].square().mean(), (x, m.filters[-1][-1].weight)
        )
        self.assertEqual(g[:, 4000:].count_nonzero(), 0)
        self.assertGreater(w.norm(), 0)
        self.assertGreater(g[:, :4000].norm(), 0)
        self.assertLess((x - p).square().mean(), 0.005)
        self.assertTrue(torch.isfinite(m(torch.zeros_like(x))).all())

    def test_no_content_can_skip_entry(self):
        torch.manual_seed(34)
        m = RefineDiT(nn.Identity())
        m.blocks = m.blocks[:2]
        h = torch.randn(2, 4096, requires_grad=True)
        spatial = torch.randn(2, 3, 4, 256, requires_grad=True)
        noise = torch.randn_like(spatial, requires_grad=True)

        def predict(raw, grid):
            return m((None, raw), grid, noise, torch.tensor([0.1, 0.7]))

        y = predict(h, spatial)
        for g in torch.autograd.grad(
            y.square().mean(),
            (
                spatial,
                h,
                noise,
                m.entry[0].weight,
                m.blocks[1].ffn[-1].weight,
                m.local["0"][-1].weight,
            ),
        ):
            self.assertGreater(g.norm(), 0)
        hook = m.entry.register_forward_hook(
            lambda mod, inputs, output: torch.zeros_like(output)
        )
        try:
            torch.testing.assert_close(predict(h, spatial), predict(-h, -spatial))
        finally:
            hook.remove()

    def test_no_target_leak_in_self_rollout(self):
        class Field:
            def endpoint(self, condition, x, t):
                return condition + x

        counts = torch.zeros(2, dtype=torch.long)
        x = torch.zeros(3, 1, 1, 1)
        c = torch.ones_like(x, requires_grad=True)
        goal = torch.full_like(x, 6, requires_grad=True)
        err, clean = rollout_loss(
            Field(), c, x, torch.tensor([0.2, 0.625, 0.875]), goal, counts
        )
        torch.testing.assert_close(clean.flatten(), torch.tensor([1.0, 4.0, 1.5]))
        self.assertEqual(counts.tolist(), [1, 3])
        err.mean().backward()
        self.assertIsNone(goal.grad)
        self.assertGreater(c.grad.norm(), 0)
