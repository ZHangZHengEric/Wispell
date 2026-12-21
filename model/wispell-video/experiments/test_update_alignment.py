import unittest

import torch

from audit_grid_subspaces import GridSubspaces
from audit_update_alignment import statistics, summarize


class AlignmentTests(unittest.TestCase):
    def test_exact_undo_has_no_net_gain(self):
        space = GridSubspaces(torch.eye(2))
        errors = torch.tensor([[[1.0, 0.0], [1.0, -2.0], [1.0, 0.0]]])
        values = statistics(space, errors, torch.tensor([[True, False]]))
        row = summarize(values["all"])
        self.assertEqual(row["cosine_local_transformer"], -1)
        self.assertEqual(row["head_reduction_from_projection_pct"], 0)
        self.assertEqual(row["transformer_reduction_pct"], 80)
        self.assertEqual(row["transformer_direct_pct"], -80)
        self.assertEqual(row["transformer_reversal_pct"], 160)
        self.assertEqual(row["transformer_scale_optimum"], 1)

    def test_partial_update_optimum_in_each_space(self):
        space = GridSubspaces(torch.eye(3)[:, :2])
        errors = torch.tensor([4.0, 2.0, 1.0]).view(1, 3, 1).expand(2, -1, 3)
        values = statistics(space, errors, torch.tensor([[True, False], [False, True]]))
        self.assertEqual(set(values), {"all", "selected", "other", "outside"})
        for v in values.values():
            row = summarize(v)
            self.assertEqual(row["transformer_scale_optimum"], 2)
            self.assertEqual(row["transformer_reduction_pct"], 75)
            self.assertEqual(row["best_scale_reduction_pct"], 100)

    def test_least_squares_agrees_with_direct_calculation(self):
        torch.manual_seed(2073)
        errors = torch.randn(40, 3, 12)
        space = GridSubspaces(torch.randn(12, 7))
        s = statistics(space, errors, torch.rand(40, 7) > 0.5)
        p, local, full = errors.double().unbind(1)
        a, b = p - local, local - full
        row = summarize(s["all"])
        scale = (local * b).sum() / b.square().sum()
        self.assertAlmostEqual(row["transformer_scale_optimum"], float(scale), 6)
        cosine = (a * b).sum() / (a.norm() * b.norm())
        self.assertAlmostEqual(row["cosine_local_transformer"], float(cosine), 6)
