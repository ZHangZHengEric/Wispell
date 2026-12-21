import unittest

from compare_full_split import paired_sources, estimate
from summarize_native_grid import step_gains


class FullSplitTests(unittest.TestCase):
    def test_each_doubling_includes_late_regressions(self):
        rows = {}
        for kind in ("image", "av", "silent"):
            row = {}
            for mode, error in zip(
                ("one", "two", "four", "eight", "sixteen"), (16, 8, 4, 2, 3)
            ):
                row[mode] = dict(
                    err=error, pixels=100, picture=error, lpips=1, ms_sttd=1,
                    detail_err=1, motion_err=1, temporal=1,
                )
            rows[kind, 1, 0] = row
        gains = step_gains(rows)
        self.assertEqual(len(gains), 12)
        self.assertAlmostEqual(gains["av/eight-four"]["psnr_db"][0], 3.01029995664)
        self.assertLess(gains["image/sixteen-eight"]["psnr_db"][2], 0)
        rows["silent", 1, 0]["two"]["pixels"] += 1
        with self.assertRaises(ValueError):
            step_gains(rows)

    @staticmethod
    def rows(score):
        return {
            ("image", src, start, 1, 12 + start): dict(
                visual=dict(pixels=10, error=score, codec=1)
            )
            for src, start in (("a", 0), ("a", 1), ("b", 0))
        }

    def test_source_grouping_and_interval(self):
        g = paired_sources(self.rows(4), self.rows(2))["image/visual"]
        r = estimate(g)
        self.assertEqual(r["windows"], 3)
        self.assertEqual(r["sources"], 2)
        self.assertEqual(r["gain"][-1], 2)
        for item in r["gain"][:3]:
            self.assertAlmostEqual(item, 3.01029995664)
        self.assertEqual(r["codec_change"][:3], [0, 0, 0])

    def test_reject_inconsistent_windows_or_reference(self):
        a = self.rows(1)
        b = self.rows(2)
        next(iter(b.values()))["visual"]["pixels"] = 11
        with self.assertRaises(ValueError):
            paired_sources(a, b)
        b.popitem()
        with self.assertRaises(ValueError):
            paired_sources(a, b)
