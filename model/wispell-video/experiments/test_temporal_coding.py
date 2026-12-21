import unittest
import torch
from audit_temporal_coding import (
    chain,
    unchain,
    pack,
    unpack,
    indices,
    truncate,
    restore,
    predict,
)
from motion_condition import search, warp
from sparse_heads import encode_pairs, decode_pairs, PairAV
from structured_media import spatial_basis


class TemporalTests(unittest.TestCase):
    def test_roundtrip(self):
        x = torch.randn(2, 4, 256, 3, 4)
        torch.testing.assert_close(unchain(chain(x)), x)
        torch.testing.assert_close(truncate(restore(truncate(x))), truncate(x))
        torch.testing.assert_close(chain(x)[:, 0], 2 * x[:, 1])

    def test_exact_budget(self):
        for h, w in [(7, 12), (12, 12)]:
            x = torch.randn(2, 256, h, w)
            ix = indices(x.device)
            code = encode_pairs(x[:, ix].permute(0, 2, 3, 1))
            for size in (2048, 4096):
                t = (
                    code
                    if size == 4096
                    else PairAV()(code.view(2, 128, 32)[:, :, :16]).flatten(1)
                )
                y = decode_pairs(t.bfloat16(), h, w).permute(0, 3, 1, 2)
                torch.testing.assert_close(unpack(pack(x, size), h, w)[:, ix], y)
                rem = size - 6 * h * w
                msg = pack(x, rem)
                self.assertEqual(msg.shape, (2, rem))
                self.assertEqual(unpack(msg, h, w).count_nonzero(), rem)

    def test_shift(self):
        x = (
            torch.arange(32 * 48)
            .view(1, 1, 1, 32, 48)
            .float()
            .expand(-1, -1, 3, -1, -1)
        )
        self.assertEqual(search(x, x).count_nonzero(), 0)
        v = torch.zeros(1, 2, 2, 2, 3)
        v[:, 1, 1] = 2
        y = warp(x, v)
        torch.testing.assert_close(y[:, 0], x[:, 0])
        torch.testing.assert_close(y[:, 1, :, :, :-2], x[:, 0, :, :, 2:])

    def test_no_invented_changes(self):
        x = torch.zeros(1, 1, 3, 32, 48)
        for _, y in predict(x.expand(-1, 4, -1, -1, -1), x, spatial_basis(), 2048):
            self.assertEqual(y.count_nonzero(), 0)
