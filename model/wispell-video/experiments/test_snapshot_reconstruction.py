import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from snapshot_reconstruction import COVERAGE, inventory, scores


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "paired/rank_motion/balanced"
        self.directory.mkdir(parents=True)

    def test_in_progress_log_is_not_a_checkpoint(self):
        run = self.directory / "V"
        run.mkdir()
        (run / "metrics.jsonl").write_text('{"step": 7}\n{"step": 8')
        (self.directory / "whole1024.log").write_text("spans 256\n")
        header, row = inventory(self.root)
        self.assertEqual(dict(zip(header, row))["logged_step"], 7)
        self.assertEqual(row[2], "-")
        warnings = io.StringIO()
        with redirect_stderr(warnings):
            self.assertEqual(len(list(scores(self.root))), 1)
        self.assertIn("Missing final report", warnings.getvalue())

    def test_require_all_modalities_and_complete_windows(self):
        log = self.directory / "whole1024.log"
        data = {
            k: dict(
                sources=s,
                spans=w,
                blocks=n,
                psnr=34,
                codec=40,
                audio_snr=20,
                codec_snr=19,
            )
            for k, (s, w, n) in COVERAGE.items()
        }
        report = dict(
            arm="frame_rank_motion",
            step=1024,
            validation="whole",
            calls=2,
            results=data,
        )
        log.write_text(json.dumps(report) + "\n")
        header, row = scores(self.root)
        self.assertEqual(dict(zip(header, row))["av_pct"], "85.00000")
        data["music"]["blocks"] -= 1
        log.write_text(json.dumps(report) + "\n")
        with self.assertRaisesRegex(ValueError, "split"):
            list(scores(self.root))
