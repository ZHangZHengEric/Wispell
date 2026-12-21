import unittest
from types import SimpleNamespace
import torch
from condition_energy import energy, budget, auxiliary_score


class ScoreTests(unittest.TestCase):
    def test_energy(self):
        x = torch.ones(1, 2, 2, 1024)
        y = torch.zeros_like(x)
        self.assertAlmostEqual(float(energy(x, x, y)), 1.0)
        self.assertEqual(energy(x, -x, y), 0)
        self.assertEqual(energy(x, x, x), 0)
        a, b, c = torch.randn(3, *x.shape, requires_grad=True).unbind(0)
        score = energy(a, b, c)
        self.assertGreater(score, 0)
        da, db, dc = torch.autograd.grad(score, (a, b, c), allow_unused=True)
        self.assertGreater(min(da.norm(), db.norm()), 0)
        self.assertIsNone(dc)

    def test_seed_and_observation(self):
        class Toy:
            noise_std = 0.08

            def encode_target_grid(self, x):
                return x

            def image_conditions(self, h, height, width, refs):
                return h.view(-1, 4, 4, 256)

            def endpoint(self, prepared, state, t):
                return prepared + state

        toy = Toy()
        toy.head = toy
        net = SimpleNamespace(visual=toy, trunk=SimpleNamespace(bypass=True))
        code = torch.randn(1, 4096, requires_grad=True)
        target = torch.randn(1, 4, 4, 256, requires_grad=True)
        state = torch.get_rng_state()
        for i in range(20):
            s = auxiliary_score(net, "image", code, target, (), None, i)
            if budget(i) is None:
                self.assertIsNone(s)
                continue
            t = auxiliary_score(net, "image", code, target, (), None, i)
            self.assertEqual(float(s), float(t))
            dc, dt = torch.autograd.grad(s, (code, target), allow_unused=True)
            self.assertIsNone(dt)
            self.assertEqual(dc.count_nonzero(), 4096 // budget(i))
        torch.testing.assert_close(torch.get_rng_state(), state)

    def test_replay_proportions(self):
        x = [budget(i) for i in range(2048)]
        self.assertLess(abs(x.count(None) / len(x) - 0.75), 0.03)
        self.assertEqual(set(x), {2, 4, 8, None})
