import json
import tempfile
import unittest
from pathlib import Path

from wispell.data import PackedTokenDataset
from wispell.holdout import split_blocks


class TinyCache(PackedTokenDataset):
    def __init__(self):
        self._length = 8192
        self._ends = [128 * self._length]

    def _sample(self, index):
        return index


class HoldoutTest(unittest.TestCase):
    def test_batch_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "holdout.json"
            ids = list(range(0, 128, 4)) + list(range(1, 128, 4)) + list(range(2, 128, 4))
            path.write_text(json.dumps(ids))
            train, val = split_blocks(TinyCache(), path)
            self.assertEqual(val.__getitems__(range(96)), ids)
            self.assertEqual(sorted(train.__getitems__(range(32))), list(range(3, 128, 4)))
            self.assertEqual(val._sample(-1), ids[-1])
            for bad in [ids[:-1], ids[:-1]+[0], ids[:-1]+[128], ids[:-1]+[True]]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    split_blocks(TinyCache(), path)
