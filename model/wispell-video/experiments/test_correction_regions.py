import unittest

import torch
from audit_correction_regions import terms, describe


class CorrectionTests(unittest.TestCase):
    def test_error_identity_and_video_partition(self):
        torch.manual_seed(66)
        gt = torch.rand(16, 3, 4, 6)
        y = gt * 0.95
        z = gt * 0.9
        prev = z.clone()
        rows = terms(z, y, gt, prev)
        self.assertEqual(rows["first"]["pixels"], 96)
        self.assertEqual(rows["observed_static"]["pixels"], 288)
        self.assertNotIn("observed_moving", rows)
        self.assertEqual(
            rows["true_static"]["pixels"] + rows["true_moving"]["pixels"], 288
        )
        for v in rows.values():
            self.assertAlmostEqual(
                v["final"], v["initial"] + v["move"] - 2 * v["dot"], places=5
            )
            self.assertAlmostEqual(describe(v)["delta_db"], 6.0206, places=3)

    def test_image_partition(self):
        gt = torch.zeros(1, 3, 8, 16)
        y = gt.clone()
        y[:, :, 1, 3] = 1
        rows = terms(y, y, gt)
        self.assertEqual(sum(v["pixels"] for v in rows.values()), 128)
        self.assertGreater(rows["edge"]["initial"], 0)
        self.assertEqual(describe(rows["edge"])["delta_db"], 0)
