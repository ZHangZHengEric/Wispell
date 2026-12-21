import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from packed_media import MediaPacks


class MediaPacksTest(unittest.TestCase):
    def test_distributed_offsets_cover_each_block_once_with_tails_and_exact_resume(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            manifests = []
            for kind, row in (
                ("image", {"file": "x.jpg", "references": ["reference.png"]}),
                ("music", {"file": "y.wav", "seconds": 2}),
                ("video", {"file": "z.mp4", "used_frames": 28}),
            ):
                path = Path(temp) / (kind + ".json")
                path.write_text(json.dumps({"train": [row], "validation": [row]}))
                manifests.append((kind, path))
            packs = MediaPacks(manifests, 3, 4, 83)
            resumed = MediaPacks(manifests, 3, 4, 83)
            positions = []
            for step in range(3):
                for rank in range(4):
                    index = 4 * step + rank
                    spans = list(packs.pack(index))
                    self.assertEqual(spans, list(resumed.pack(index)))
                    self.assertEqual(sum(n for _, _, _, n in spans), 3)
                    for kind, row, start, n in spans:
                        self.assertTrue(Path(row["file"]).is_absolute())
                        positions.extend((kind, i) for i in range(start, start + n))
            expected = [
                (k, i)
                for k, n in (("image", 1), ("music", 12), ("video", 7))
                for i in range(n)
            ]
            self.assertEqual(Counter(positions[:20]), Counter(expected))
            self.assertNotEqual(positions[:16], positions[20:36])

            cursor = 5  # Old shuffle splits a span at migration.
            packs.shuffle_sources_after = cursor
            packs.order.cache_clear()
            actual = []
            for index in range(7):
                for kind, row, start, n in packs.pack(index):
                    actual.extend((kind,j) for j in range(start,start+n))
            self.assertEqual(positions[:cursor],actual[:cursor])
            self.assertEqual(Counter(actual[:20]),Counter(expected))
            # In following epochs each original sample is read chronologically.
            following = []
            for index in range(6,14):
                for kind,row,start,n in packs.pack(index):
                    following.extend((kind,j) for j in range(start,start+n))
            for kind in ("music","video"):
                seq=[j for k,j in following[2:22] if k==kind]
                self.assertEqual(seq,sorted(seq))
