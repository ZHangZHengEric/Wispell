import unittest

from wispell.audio_sft import conversation, sample_epoch


class AudioSFTTest(unittest.TestCase):
    def test_weighted_and_held_out(self):
        rows = [dict(conversation("a"), split="train", sample_weight=0),
                dict(conversation("b"), split="train", sample_weight=1, captions=["c", "d"])]
        result = list(sample_epoch(rows, 20, 13))
        self.assertEqual({r["messages"][0]["content"] for r in result}, {"c", "d"})
        self.assertEqual(rows[1]["messages"][0]["content"], "b")
        rows[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            list(sample_epoch(rows, 1, 0))
