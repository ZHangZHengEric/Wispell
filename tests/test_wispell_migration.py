import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.migrate_wispell import TYPES, migrate


class MigrationTest(unittest.TestCase):
    def test_preview_backup_and_repeat(self):
        for old, (new, source, target) in TYPES.items():
            with self.subTest(old=old), TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                cfg = {"model_type": old, "architectures": [source], "hidden_size": 4096}
                original = json.dumps(cfg).encode()
                path.write_bytes(original)
                self.assertTrue(migrate(path))
                self.assertEqual(path.read_bytes(), original)
                self.assertTrue(migrate(path, True))
                self.assertFalse(migrate(path, True))
                self.assertEqual(json.loads(path.read_bytes()), dict(cfg, model_type=new, architectures=[target]))
                self.assertEqual(path.with_name("config.pre-wispell.json").read_bytes(), original)

    def test_unrelated_architecture_untouched(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text('{"model_type":"qwen3"}')
            self.assertFalse(migrate(path, True))
            self.assertEqual(list(path.parent.iterdir()), [path])
