from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from compare_wave_ema import compare, replay_pair


def sample():
    rows = {}
    for label in ("image", "music", "av", "silent"):
        key = (label, "example", 2, 1, 987)
        row = {}
        if label != "music":
            row["visual"] = dict(pixels=100, error=3, codec=1)
        if label in ("music", "av"):
            row["sound"] = dict(power=30, error=6, codec=8)
        rows[key] = row
    return {key: deepcopy(rows) for key in ("live", "ema", "projection", "combined")}


class EMAPairsTest(unittest.TestCase):
    def test_isolated_audio_cannot_substitute_for_joint_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.jsonl"
            data = {
                k: dict(power=10, error=e)
                for k, e in (("full", 2), ("codec", 4), ("head_ridge", 1))
            }
            records = [
                json.dumps(dict(kind=k, id=1, start=3, n=4, terms=data))
                for k in ("music", "av")
            ]
            path.write_text("\n".join(records))
            arms = replay_pair(path, path)
            with self.assertRaisesRegex(ValueError, "modality"):
                compare(arms)
            result = compare(arms, audio_only=True)
            self.assertEqual(result["blocks"], 8)
            self.assertAlmostEqual(
                result["paired"]["combined-live"]["av"]["gain"][0], 3.0103, places=4
            )
            path.write_text("\n".join(records + records))
            with self.assertRaisesRegex(ValueError, "invalid audio"):
                replay_pair(path, path)

    def test_conditional_gain(self):
        arms = sample()
        for row in arms["combined"].values():
            if "sound" in row:
                row["sound"]["error"] /= 2
        data = compare(arms)
        self.assertEqual(data["blocks"], 4)
        self.assertAlmostEqual(
            data["paired"]["combined-projection"]["music"]["gain"][0], 3.0103, places=4
        )
        self.assertEqual(data["paired"]["ema-live"]["av"]["gain"][0], 0)

    def test_reject_changed_visual_or_codec_even_if_aggregate_matches(self):
        arms = sample()
        av = ("av", "example", 2, 1, 987)
        silent = ("silent", "example", 2, 1, 987)
        arms["ema"][av]["visual"]["error"] += 1
        arms["ema"][silent]["visual"]["error"] -= 1
        with self.assertRaisesRegex(ValueError, "visual"):
            compare(arms)
        arms = sample()
        arms["combined"][av]["sound"]["codec"] += 1
        with self.assertRaisesRegex(ValueError, "codec"):
            compare(arms)
