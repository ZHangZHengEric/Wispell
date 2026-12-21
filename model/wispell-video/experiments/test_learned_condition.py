import unittest
from types import SimpleNamespace

import torch

from learned_condition import LearnRead, LearnWrite
from refinement_heads import rollout_loss


class LearnedConditionTests(unittest.TestCase):
    def test_full_visual_path_at_multiple_sizes(self):
        torch.manual_seed(113)
        reader, writer = LearnRead(), LearnWrite()
        for h, w in ((7, 12), (12, 7), (8, 8), (18, 32)):
            z = torch.randn(2, h, w, 256, requires_grad=True)
            code = reader(z)
            self.assertEqual(code.shape, (2, 4096))
            y = writer(code, h, w)
            self.assertEqual(y.shape, z.shape)
            dx, dc, *params = torch.autograd.grad(
                y[0].square().mean(),
                (z, code, *reader.parameters(), *writer.parameters()),
            )
            for grad in (dx, dc):
                self.assertTrue(grad[0].ne(0).all())
                self.assertEqual(grad[1].count_nonzero(), 0)
            for grad in params:
                self.assertTrue(grad.isfinite().all())
                self.assertGreater(grad.norm(), 0)

    def test_layout_supervision_reaches_encoder_only_through_condition(self):
        reader, writer = LearnRead(), LearnWrite()
        z = torch.randn(2, 8, 12, 256, requires_grad=True)
        layout = writer(reader(z), 8, 12)
        target = torch.randn_like(layout, requires_grad=True)
        core = torch.nn.Linear(256, 256)
        head = SimpleNamespace(
            endpoint=lambda prepared, state, t: core(prepared[1]),
            cell_weight=2,
            cell_floor=0.001,
            layout_weight=1,
        )
        error, clean = rollout_loss(
            head,
            (None, layout),
            torch.randn_like(layout),
            torch.tensor([0.3, 0.9]),
            target,
            torch.zeros(2),
        )
        torch.autograd.backward(
            error.mean(), inputs=tuple(core.parameters()), retain_graph=True
        )
        self.assertIsNone(z.grad)
        grads = [p.grad.clone() for p in core.parameters()]
        head.layout_loss.backward()
        self.assertIsNone(target.grad)
        self.assertGreater(z.grad.norm(), 0)
        for prev, p in zip(grads, core.parameters()):
            torch.testing.assert_close(prev, p.grad)

    def test_initial_position_map_is_an_isometry_on_smaller_side(self):
        from learned_condition import SpatialMap

        space = SpatialMap()
        for h, w in ((7, 12), (12, 7), (8, 16), (18, 32)):
            mat = space(h, w)
            gram = mat.T @ mat if h * w <= 128 else mat @ mat.T
            torch.testing.assert_close(gram, torch.eye(len(gram)), atol=2e-5, rtol=1e-5)
