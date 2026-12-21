import math
import unittest

import torch

from train_omni_v2 import Scores


class AudioScores(unittest.TestCase):
    def test_paths_mask_gain_and_offset(self):
        metrics = Scores("cpu")
        x = torch.tensor([-1., 1., -1., 1., 99.])
        noise = torch.tensor([-1., -1., 1., 1., 99.])
        valid = torch.tensor([True] * 4 + [False])
        for kind in ("av", "music"):
            for direct in (True, False):
                y = (2 if direct else 1) * (x + 0.5 * noise) + 1
                for sl in (slice(0, 2), slice(2, 5)):
                    metrics.add(kind, y[sl], x[sl], direct, valid[sl], source=1)
        out = metrics.finish("train_eval")
        for kind in ("audio", "video_audio"):
            for path, scale in (("codec_audio", 2), ("audio", 1)):
                key = f"train_eval/{kind}/{path}"
                self.assertAlmostEqual(out[key + "_si_snr"], 10 * math.log10(4))
                self.assertAlmostEqual(out[key + "_rms_ratio"], math.sqrt(1 + scale**2 * 1.25))
                self.assertIn(key + "_snr", out)

    def test_silent_masked_and_distinct_sources(self):
        metrics = Scores("cpu")
        x = torch.tensor([-1., 1., -1., 1.])
        valid = torch.ones_like(x, dtype=torch.bool)
        metrics.add("music", x, x * 0, True, valid)
        metrics.add("av", x, x, True, ~valid)
        for i, scale in enumerate((1, 4)):
            metrics.add("music", x * scale, x, False, valid, source=i)
        out = metrics.finish("train_eval")
        self.assertNotIn("train_eval/audio/codec_audio_si_snr", out)
        self.assertNotIn("train_eval/audio/codec_audio_rms_ratio", out)
        self.assertFalse(any("video_audio" in key for key in out))
        self.assertGreater(out["train_eval/audio/audio_si_snr"], 100)

    def test_ratio(self):
        from omni_metric_keys import compact_audio_rms
        metrics = Scores("cpu")
        x = torch.tensor([2., -2.])
        metrics.add("music", x / 2, x, valid=torch.ones_like(x, dtype=torch.bool))
        key = "train_eval/audio/audio"
        self.assertEqual(metrics.finish("train_eval")[key + "_rms_ratio"], 0.5)
        for p in (key, "train_eval/video_audio/codec_audio"):
            row = {p + "_original_rms": 2., p + "_reconstructed_rms": 1., "train/loss": 3.}
            new = compact_audio_rms(row)
            self.assertEqual(new, {p + "_rms_ratio": 0.5, "train/loss": 3.})
            self.assertEqual(compact_audio_rms(new), new)
            row[p + "_original_rms"] = 0.
            self.assertEqual(compact_audio_rms(row), {"train/loss": 3.})
