import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
import continuous_media_eval as ev
import train_mixed_reconstruction as train


def frames(path, start, count, **kwargs):
    return np.broadcast_to(
        (np.arange(start, start + count) // 4 + 1)[:, None, None, None],
        (count, 16, 16, 3),
    ).astype(np.uint8)


def audio(path, start, count):
    x = torch.zeros(1, count * 4000)
    return x, x.bool()


class TestSequenceHistory(unittest.TestCase):
    def test_prefetch(self):
        a = {"file": "a"}
        b = {"file": "b"}

        class Packs:
            def pack(self, index):
                if index:
                    return iter([("video", a, 11, 1)])
                return iter(
                    [
                        ("video", a, 7, 2),
                        ("video", b, 9, 1),
                        ("video", a, 9, 2),
                        ("video", a, 6, 1),
                    ]
                )

        with patch(
            "render_media_av.read_frames", side_effect=frames
        ) as read, patch.object(train, "aligned_audio", audio), ThreadPoolExecutor(
            2
        ) as pool:
            for readers in (None, pool):
                read.reset_mock()
                items, _, inputs = train.load_cpu_pack(Packs(), 0, 192, readers)
                self.assertEqual(
                    [int(v[0][0, 0, 0, 0, 0]) for v in inputs], [0, 0, 9, 0]
                )
                self.assertEqual(
                    [int(v[0][1, 0, 0, 0, 0]) for v in inputs], [8, 10, 10, 7]
                )
                self.assertEqual(sum(c.args[2] for c in read.call_args_list), 6 * 4)
                _, _, more = train.load_cpu_pack(Packs(), 1, 192, readers)
                self.assertFalse(more[0][0][0].any())

    def test_music_boundary(self):
        log = []

        class Net:
            def observed(self, kind, none, wave, mask):
                return wave.reshape(-1, ev.SAMPLES), None

            @property
            def trunk(self):
                return self

            def forward_cached(self, x, types, cache, offset):
                log.append((offset, cache, len(x)))
                return x, True

            def reconstruct_music(self, chunk, block_condition):
                return block_condition.reshape_as(chunk), None

        wave = torch.rand(1, 7 * ev.SAMPLES)
        result = list(ev.music_batches(Net(), wave, 3, sequence_length=5))
        self.assertEqual(log, [(0, None, 3), (3, True, 2), (0, None, 2)])
        torch.testing.assert_close(torch.cat([x[1] for x in result], 1), wave)

    def test_eval_boundary_inside_batch(self):
        log = []

        class Net:
            def observed(self, kind, clip, *unused):
                return clip[1:], None

            @property
            def trunk(self):
                return self

            def forward_cached(self, x, types, cache, offset):
                log.append((offset, cache))
                return x, True

            def __call__(self, clip, *args, spatial_prefix, **kwargs):
                log.append((int(clip[0, 0, 0, 0, 0]), len(spatial_prefix)))
                return None, None, None

        row = dict(file="a", start_block=7, target_blocks=7, used_frames=56)
        with patch("render_media_av.read_frames", side_effect=frames), patch.object(
            ev, "aligned_audio", audio
        ):
            list(ev.video_batches(Net(), row, 192, 3, 1, "cpu", sequence_length=5))
        self.assertEqual(
            log, [(0, None), (0, 3), (3, True), (10, 5), (0, None), (0, 2)]
        )
