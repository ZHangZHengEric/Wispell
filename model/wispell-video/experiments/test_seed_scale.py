import unittest

import numpy as np
from summarize_seed_scale import rank, report, scale


class SeedScaleTests(unittest.TestCase):
    def test_all_pairs_with_unequal_pixel_counts(self):
        rng = np.random.default_rng(97)
        rows, errors, distances = [], [], []
        for size in (4, 1, 300, 100):
            x = rng.random((4, size))
            gt = rng.random(size)
            errors.append(np.square(x - gt).sum() / 4)
            distances.append(np.square(x[:, None] - x[None, :]).sum() / 12)
            rows.append(dict(power=x.var(0).sum(), error=errors[-1], pixels=size))
        stats = scale(rows, 4)
        self.assertAlmostEqual(stats["ratio"], np.sqrt(sum(distances) / sum(errors)))
        self.assertAlmostEqual(stats["pair_rms"], 255 * np.sqrt(sum(distances) / 405))

    def test_ties_collapse_and_invalid_spread(self):
        np.testing.assert_allclose(rank(np.array([9, 4, 4, 6])), [3, 0.5, 0.5, 2])
        a = dict(pixels=2, power=0, error=4)
        self.assertEqual(scale([a], 2)["ratio"], 0)
        self.assertIsNone(scale([a], 2)["spearman"])
        with self.assertRaises(ValueError):
            scale([dict(a, power=10)], 4)
        row = dict(kind="image", source=1, clear=a, weak=a)
        with self.assertRaisesRegex(ValueError, "independent"):
            report([row, row], 4)
