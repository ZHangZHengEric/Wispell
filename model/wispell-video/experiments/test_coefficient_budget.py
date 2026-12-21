import unittest

import torch

from audit_coefficient_budget import candidates, transform, inverse, fixed, sparse


class RateTests(unittest.TestCase):
    def test_invertible_without_averaging(self):
        x = torch.randn(2, 4, 8, 3, 5)
        y = transform(x)
        torch.testing.assert_close(y[:, 0], 2 * x[:, 1])
        torch.testing.assert_close(inverse(y), x)
        torch.testing.assert_close(inverse(transform(x[:, :1])), x[:, :1])

    def test_per_item_capacity(self):
        x = torch.rand(2, 4, 16, 3, 5) + 1
        for y in [fixed(x, 83, [0, 0, 1, 0, 2, 0, 3, 0]), sparse(x, 83)]:
            self.assertEqual(y.flatten(1).count_nonzero(1).tolist(), [83, 83])
        for mode, y in candidates(x, 84):
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.isfinite(y).all())
