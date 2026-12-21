import unittest

import torch
from audit_grid_subspaces import GridSubspaces


class GridSubspaceTests(unittest.TestCase):
    def test_nonorthogonal_and_empty(self):
        basis = torch.tensor([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
        mask = torch.tensor(
            [[True, False], [True, True], [False, True], [False, False]]
        )
        e = torch.tensor([[[3.0, 1.0, 2.0]]]).expand(4, 2, -1)
        result = GridSubspaces(basis).energy(e, mask)
        expected = torch.tensor(
            [[9.0, 1.0, 4.0], [10.0, 0.0, 4.0], [8.0, 2.0, 4.0], [0.0, 10.0, 4.0]]
        )
        torch.testing.assert_close(result, expected[:, None].expand_as(result))

    def test_random_rectangular_matches_lstsq(self):
        torch.manual_seed(82)
        for d in (8, 32):
            writer = torch.randn(d, 8)
            x = torch.randn(6, 3, d)
            keep = torch.rand(6, 8) > 0.5
            parts = GridSubspaces(writer).energy(x, keep)
            torch.testing.assert_close(
                parts.sum(-1), x.square().sum(-1), rtol=1e-4, atol=1e-6
            )
            for i in range(len(x)):
                active = writer[:, keep[i]]
                pred = active @ torch.linalg.lstsq(active, x[i].T).solution
                torch.testing.assert_close(
                    parts[i, :, 0], pred.square().sum(0), rtol=1e-4, atol=1e-6
                )
