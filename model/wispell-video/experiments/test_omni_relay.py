import io
import unittest

from sync_omni_metrics import records


class RelayTests(unittest.TestCase):
    def test_resume_filter_and_partial_line(self):
        stream = io.StringIO(
            '{"step":1}\n'
            '{"step":2,"sample":"private","train/loss":2.1,'
            '"train_jump/music/audio_original_rms":2,'
            '"train_jump/music/audio_reconstructed_rms":1}\n'
            '{"step":3'
        )
        self.assertEqual(
            list(records(stream, 1, 3, False)),
            [(2, {"train/loss": 2.1, "train_eval/audio/audio_rms_ratio": 0.5})],
        )

    def test_missing_step(self):
        with self.assertRaises(ValueError):
            list(records(io.StringIO('{"step":3}\n'), 1, 3, False))
