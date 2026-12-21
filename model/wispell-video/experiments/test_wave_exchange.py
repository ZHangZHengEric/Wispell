import json
from pathlib import Path
import tempfile
import unittest

import torch

from audit_wave_exchange import effects, exchange, verify
from refinement_heads import WaveHead
from still_and_sound import PatchAudioReconstructor


class ExchangeTests(unittest.TestCase):
    def test_exchange_holds_codec_and_input_constant(self):
        codecs = [PatchAudioReconstructor() for _ in range(2)]
        heads = [WaveHead() for _ in range(2)]
        with torch.no_grad():
            heads[1].output.bias.add_(0.25)
        w = torch.randn(1, 4000)
        valid = torch.ones_like(w, dtype=torch.bool)
        valid[:, :25] = False
        out = exchange(codecs, heads, w, valid)
        for i, codec in zip("ab", codecs, strict=True):
            plain, _ = codec(w.masked_fill(~valid, 0))
            torch.testing.assert_close(out["codec_" + i], plain)
            for j, head in zip("ab", heads, strict=True):
                torch.testing.assert_close(out[i + j], head(plain))
            self.assertFalse(torch.equal(out[i + "a"], out[i + "b"]))

    def test_interaction_is_not_double_counted(self):
        x = effects(dict(aa=1, ab=2, ba=3, bb=8))
        self.assertEqual(x, dict(joint=7, head=3, codec=4, interaction=4))

    def test_replay_requires_all_windows_and_correct_errors(self):
        refs, rows = [], []
        for k in ("music", "av"):
            refs.append(
                dict(
                    label=k,
                    source=k,
                    start=1,
                    n=2,
                    sound=dict(power=9, error=2, codec=4),
                )
            )
            rows.append(
                dict(
                    kind=k,
                    id=k,
                    start=1,
                    n=2,
                    terms=dict(aa=dict(power=9, error=2), codec_a=dict(error=4)),
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text("\n".join(map(json.dumps, refs)))
            self.assertEqual(verify(rows, path, "a"), 0)
            with self.assertRaises(ValueError):
                verify(rows + rows, path, "a")
            rows[0]["terms"]["aa"]["error"] = 1
            with self.assertRaises(ValueError):
                verify(rows, path, "a")
