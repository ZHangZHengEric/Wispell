import unittest
import torch
from audit_seed_response import conditions, metrics, aggregate, reduce_visual_pairs


class SeedTests(unittest.TestCase):
    def test_only_current_frames_change(self):
        calls = []

        class RecordingNet:
            def observed(self, kind, x, w, m):
                calls.append((x, w, m))
                return torch.zeros(len(x) - 1, 4096), None

        x = torch.randint(0, 255, (4, 4, 16, 32, 3), dtype=torch.uint8)
        wave = torch.randn(1, 12000)
        mask = wave > 0
        codes = conditions(RecordingNet(), "video", x, wave, mask)
        self.assertEqual(codes[1].shape, codes[0].shape)
        for i, (clip, w, m) in enumerate(calls[1:]):
            torch.testing.assert_close(clip[0], x[i])
            self.assertFalse(torch.equal(clip[1], x[i + 1]))
            torch.testing.assert_close(w, wave[:, 4000 * i : 4000 * (i + 1)])
            torch.testing.assert_close(m, mask[:, 4000 * i : 4000 * (i + 1)])

    def test_matched_ratios_and_pixel_weight(self):
        rows = []
        for kind in ("av", "image", "silent"):
            for size in (1, 4):
                a = torch.zeros(size)
                b = torch.ones_like(a)
                rows.append(
                    dict(
                        kind=kind, clear=metrics([a, b / 2], a), weak=metrics([a, b], a)
                    )
                )
        for v in aggregate(rows).values():
            self.assertEqual(v["higher"], 2)
            self.assertEqual(v["median_ratio"], 2)
            self.assertEqual(v["weak"]["sd"], 127.5)

    def test_ranked_pairs_do_not_change_sound(self):
        x = torch.randn(2, 4096)
        av = torch.tensor([True, False])
        for factor in (2, 4, 8):
            y = reduce_visual_pairs(x, av, factor)
            s = x.reshape(2, 128, 32)
            t = y.reshape(2, 128, 32)
            torch.testing.assert_close(s[0, :, 16:], t[0, :, 16:])
            self.assertEqual(t[1, :, 16:].count_nonzero(), 0)
            for j, count in enumerate((2048 // factor, 4096 // factor)):
                before = s[j, :, :16].flatten()
                after = t[j, :, :16].flatten()
                torch.testing.assert_close(before[:count], after[:count])
                self.assertEqual(after[count:].count_nonzero(), 0)
