import unittest

from compare_training_arms import COUNTS, config_key, gains, verify_batches


class TrainingArmsTests(unittest.TestCase):
    def test_ignore_only_the_arm_name(self):
        def run(arm, digest):
            return dict(
                step=4,
                packs_seen=4,
                config=dict(
                    trunk_parameters=0, manifests=[("image", digest), ("trial", arm, "cfg")]
                ),
            )

        a = run("local", "1")
        self.assertEqual(config_key(a), config_key(run("cell", "1")))
        self.assertNotEqual(config_key(a), config_key(run("cell", "2")))
        a["config"]["trunk_parameters"] = 1
        with self.assertRaises(ValueError):
            config_key(a)

    def test_same_total_different_order_is_invalid(self):
        row = {"train/" + k: 1 for k in (*COUNTS, "lr", "audio_lr", "codec_lr")}
        x = [dict(row, step=1), dict(row, step=2)]
        y = [r.copy() for r in x]
        self.assertEqual(verify_batches(x, y, 2)["tokens"], 2)
        y[0]["train/images"] = 0
        y[1]["train/images"] = 2
        with self.assertRaisesRegex(ValueError, "images"):
            verify_batches(x, y, 2)

    def test_gains_sign_and_reference(self):
        def samples(err):
            v = dict(
                err=err, power=2, pixels=22, picture=1, lpips=1, ms_sttd=1,
                detail_err=1, motion_err=1, temporal=1,
            )
            return {
                (m, 1, 0): dict(one=v, two=v, projector=v, sound=v)
                for m in ("image", "av", "silent", "music")
            }

        x, y = samples(4), samples(2)
        out = gains(x, y)
        self.assertAlmostEqual(out["av/two"]["psnr_db"][0], 3.01029995664)
        self.assertAlmostEqual(out["music/sound"]["snr_db"][0], 3.01029995664)
        y["av", 1, 0]["sound"]["power"] = 3
        with self.assertRaisesRegex(ValueError, "reference"):
            gains(x, y)
