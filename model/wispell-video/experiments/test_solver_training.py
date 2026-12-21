import unittest
import torch
from torch import nn
from refinement_heads import (
    RefineDiT, feedback_prefix, rollout_loss, solver_state, with_prediction,
)


class Field(nn.Module):
    solver_training = True

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.visits = []

    def endpoint(self, prepared, x, t):
        self.visits.append((float(t[0]), torch.is_grad_enabled()))
        return self.weight * x.sin() + prepared


class SolverTests(unittest.TestCase):
    def test_clean_feedback_is_per_solve_and_teacher_free(self):
        class Model(Field):
            use_feedback = True

            def endpoint(self, prepared, x, t):
                ctx, layout = prepared
                last = ctx[2] if len(ctx) == 4 else None
                self.visits.append((last, torch.is_grad_enabled()))
                return self.weight * x.sin() + layout + (0 if last is None else last * 0.1)

        for steps in (1, 2, 4, 8, 16):
            model = Model()
            noise = torch.randn(2, 1, 1, 256)
            layout = torch.randn_like(noise, requires_grad=True)
            prepared = ((None, torch.randn(2, 4096)), layout)
            y, _ = feedback_prefix(model, prepared, noise, steps, steps)
            self.assertEqual(len(model.visits), steps)
            expected = noise
            previous = None
            for i, (seen, _) in enumerate(model.visits):
                if i == 0:
                    self.assertIsNone(seen)
                else:
                    torch.testing.assert_close(seen, previous)
                    self.assertFalse(seen.requires_grad)
                previous = expected.sin() + layout + (0 if i == 0 else 0.1 * previous)
                expected = expected + (previous - expected) / (steps - i)
            torch.testing.assert_close(y, expected)
            if steps == 1:
                continue
            # Select the final trainable call for the same number of steps.
            index = steps.bit_length() - 2
            draw = 0.75 + (index + 1 - 0.5 / (steps - 1)) / 16
            u = torch.tensor([draw, 0.4])
            counts = torch.zeros(2, dtype=torch.long)
            for target in (noise, -noise):
                model.visits.clear()
                error, pred = rollout_loss(model, prepared, noise, u, target, counts)
                torch.testing.assert_close(pred, previous)
                self.assertIsNone(model.visits[0][0])
                self.assertEqual([v[1] for v in model.visits], [False] * (steps - 1) + [True])
            error.mean().backward()
            self.assertGreater(layout.grad.norm(), 0)
            self.assertGreater(model.weight.grad.abs(), 0)
            for draw in (0.2, 0.64):
                model.visits.clear()
                rollout_loss(model, prepared, noise, torch.tensor([draw, 0.4]), noise, counts)
                self.assertEqual(model.visits, [(None, True)])

    def test_feedback_enters_first_ffn_only(self):
        m = RefineDiT(nn.Identity())
        m.blocks = m.blocks[:1]
        block = m.blocks[0]
        block.feedback = nn.Linear(256, 512, bias=False)
        for f in (1, 4):
            raw = torch.randn(2, 4096)
            z = torch.randn(2, 2, 3, 256 * f, requires_grad=True)
            prev = torch.randn_like(z, requires_grad=True)
            ctx = (None, raw) if f == 1 else (None, None, raw)
            conditioned, spatial = with_prediction((ctx, z), prev)
            t = torch.tensor([0.25, 0.75])
            noise = torch.randn_like(z)
            pred = m(conditioned, spatial, noise, t)
            pred[0].square().mean().backward()
            self.assertIsNone(prev.grad)
            self.assertGreater(z.grad[0].norm(), 0)
            self.assertEqual(z.grad[1].count_nonzero(), 0)
            self.assertGreater(block.feedback.weight.grad.norm(), 0)
            hook = block.ffn.register_forward_hook(lambda m, a, b: torch.zeros_like(b))
            try:
                torch.testing.assert_close(m(conditioned, spatial, noise, t),
                                           m(ctx, z, noise, t), atol=0, rtol=0)
            finally:
                hook.remove()

    def test_exact_inference_prefix_and_gradients(self):
        for i, steps in enumerate((2, 4, 8, 16)):
            for stop in range(1, steps):
                u0 = 0.75 + (i + (stop - 0.5) / (steps - 1)) / 16
                u = torch.tensor([u0, 0.2])
                model = Field()
                x = torch.randn(2, 2, 2, 256)
                p = torch.randn_like(x, requires_grad=True)
                target = torch.randn_like(x, requires_grad=True)
                counts = torch.zeros(2, dtype=torch.long)
                err, y = rollout_loss(model, p, x, u, target, counts)
                golden = x
                for j in range(stop):
                    golden = golden + (golden.sin() + p - golden) / (steps - j)
                torch.testing.assert_close(y, golden.sin() + p)
                self.assertEqual(
                    model.visits, [(k / steps, k == stop) for k in range(stop + 1)]
                )
                err.mean().backward()
                self.assertIsNone(target.grad)
                self.assertGreater(p.grad.norm(), 0)
                self.assertGreater(model.weight.grad.abs(), 0)
                self.assertEqual(counts.tolist(), [0, 2])

    def test_sampling_modes(self):
        model = Field()
        x = torch.zeros(2, 1, 1, 1)
        goal = torch.ones_like(x)
        for u0 in (0.0, 0.1, 0.4999):
            z, t = solver_state(model, goal, x, torch.tensor([u0, 0.9]), goal)
            torch.testing.assert_close(z, x)
            self.assertEqual(t.count_nonzero(), 0)
        z, t = solver_state(model, goal, x, torch.tensor([0.625, 0.3]), goal)
        torch.testing.assert_close(t, torch.tensor([0.5, 0.3]))
        torch.testing.assert_close(z.flatten(), t)
        self.assertEqual(model.visits, [])

    def test_rollout_independent_of_target(self):
        model = Field()
        x = torch.randn(2, 1, 1, 256)
        u = torch.tensor([0.99999, 0.3])
        a, t = solver_state(model, x, x, u, x)
        b, _ = solver_state(model, x, x, u, -x)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(t, torch.full_like(t, 15 / 16))
