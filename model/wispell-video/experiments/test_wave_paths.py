import unittest
from types import SimpleNamespace

import torch
from aligned_heads import PackSound, PackedAV
from audit_wave_paths import terms, predict, summarize, tr, oracle_gain
from audit_reconstruction_target import project_sound
from consistent_sound import match_slots as consistent
from refinement_heads import AudioSlots, WaveHead
from still_and_sound import PatchAudioReconstructor


class SoundTest(unittest.TestCase):
    def test_orthogonal_projection(self):
        a = torch.randn(64, 125) / 11
        inverse = torch.linalg.pinv(a.double()).float()
        x = torch.randn(3, 4000)
        z = (x.view(3, -1, 125) @ a.T).reshape(3, 1, 2048)
        y = torch.randn_like(x)
        out = consistent(y, z, a, inverse)
        torch.testing.assert_close(
            out.view(3, -1, 125) @ a.T, z.view(3, -1, 64), atol=3e-6, rtol=1e-5
        )
        self.assertLess((out - x).norm(), (y - x).norm())
        torch.testing.assert_close(consistent(x, z, a, inverse), x)
        torch.testing.assert_close(consistent(y[:1], z[:1], a, inverse), out[:1])

    def test_oracle_uses_valid_block_only(self):
        w = torch.randn(2, 8000)
        x = w.clone()
        x[:, :4000] *= 3
        x[:, 4000:] *= -0.2
        mask = torch.ones_like(w, dtype=torch.bool)
        mask[:, 125:251] = False
        x[~mask] = 1000
        torch.testing.assert_close(oracle_gain(x, w, mask)[mask], w[mask])
        self.assertEqual(oracle_gain(torch.zeros_like(x), w, mask).count_nonzero(), 0)

    def test_error_matches_trainer(self):
        torch.manual_seed(821)
        w = torch.randn(1, 8000) * 0.05
        valid = torch.ones_like(w, dtype=torch.bool)
        valid[:, :108] = False
        y = w + 0.002 * torch.randn_like(w)
        pred = {
            k: y
            for k in [
                "full",
                "slots",
                "codec",
                "head_fp32",
                "full_fp32",
                "slots_fp32",
                "without_encoder",
            ]
        }
        row = terms(w, valid, pred)[0]
        report = summarize(
            [dict(kind=k, id=31, n=2, terms=row) for k in ("music", "av")]
        )
        counts = [
            0,
            0,
            0,
            int(valid.sum()),
            *[int(tr.audio_windows(valid, s).sum()) for s in tr.WINDOWS],
        ]
        loss = tr.audio_terms(y, w, valid, counts)
        self.assertAlmostEqual(
            report["music"]["scores"]["full"]["objective"], float(loss), places=7
        )
        self.assertEqual(report["av"]["gains"]["full-slots"][0], 0)

    def test_sample_independence(self):
        w = torch.randn(2, 4000)
        valid = torch.ones_like(w, dtype=torch.bool)
        x = terms(w, valid, {"m": w * 0.5})
        torch.testing.assert_close(
            torch.tensor(list(x[0]["m"].values())),
            torch.tensor(
                list(terms(w[:1], valid[:1], {"m": w[:1] * 0.5})[0]["m"].values())
            ),
        )

    def test_exact_identity_slots(self):
        idx = torch.arange(4096).reshape(128, 32)[:, 16:].reshape(-1)
        f = PackedAV(idx)
        f.sound = AudioSlots(idx)
        net = SimpleNamespace(
            trunk=SimpleNamespace(bypass=True),
            fusion=f,
            sound=PatchAudioReconstructor(),
            wave_head=WaveHead(),
            audio_in=PackSound(),
            audio_out=AudioSlots(idx),
        )
        w = torch.randn(2, 4000)
        mask = torch.ones_like(w, dtype=torch.bool)
        d = predict(net, w, mask)
        torch.testing.assert_close(d["slots"], d["codec"])
        torch.testing.assert_close(d["slots_fp32"], d["codec_fp32"])
        meta = dict(arm="frame_cell", step=1024)
        variant = project_sound(net, meta)
        self.assertEqual(meta["arm"], "frame_cell")
        self.assertEqual(variant["arm"], "frame_cell_sound_projection")
        with self.assertRaises(ValueError):
            project_sound(net, meta)
        constrained = predict(net, w, mask)
        torch.testing.assert_close(constrained["before_constraint"], d["full"])
        torch.testing.assert_close(constrained["full"], d["head_ridge"])
        torch.testing.assert_close(constrained["slots_ridge"], d["slots_ridge"])
        net.match_sound = False
        net.wave_encoder = WaveHead()
        with self.assertRaises(ValueError):
            project_sound(net, meta)
        d = predict(net, w, mask)
        torch.testing.assert_close(
            d["without_encoder"], predict_without_encoder(net, w, mask)
        )


def predict_without_encoder(net, w, m):
    del net.wave_encoder
    return predict(net, w, m)["full"]
