import unittest

import torch

from audit_av_budget import mute_slots, summarize


class AVBudgetTests(unittest.TestCase):
    def test_only_audio_slots_are_muted(self):
        raw = torch.randn(4, 4096)
        before = raw.clone()
        muted = mute_slots(raw).view(4, 128, 32)
        self.assertTrue(torch.equal(raw, before))
        self.assertTrue(torch.equal(muted[..., :16], raw.view_as(muted)[..., :16]))
        self.assertEqual(muted[..., 16:].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            mute_slots(raw[:, :2048])

    def test_paired_sources_and_replay(self):
        rows, refs = [], {}
        for i in range(2):
            scores = {
                k: [8, 6, 2]
                for k in (
                    "av",
                    "muted",
                    "plain_av",
                    "plain_visual_only",
                    "av_projector",
                    "visual_only_projector",
                )
            }
            scores.update(codec=[1, 0.5, 0.5], visual_only=[4, 3, 1])
            rows.append(
                dict(
                    source="a",
                    start=i * 4,
                    seed=i,
                    n=4,
                    pixels=120,
                    first_pixels=30,
                    scores=scores,
                    moved={"av": [0, 1, 1, 1]},
                )
            )
            refs["av", "a", i * 4, 4, i] = dict(
                visual=dict(pixels=120, codec=1, error=8, first=6, later=2)
            )
        result = summarize(rows, refs)
        self.assertEqual(result["sources"], 1)
        self.assertEqual(result["windows"], 2)
        self.assertEqual(result["moved"]["av"], 6)
        self.assertAlmostEqual(
            result["pixels"]["gain"]["visual_only-muted"][0], 3.0103, 4
        )
        self.assertEqual(result["later"]["gain"]["muted-av"][0], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:1], refs)
        rows[0]["scores"]["av"][0] = 5
        with self.assertRaises(ValueError):
            summarize(rows, refs)
