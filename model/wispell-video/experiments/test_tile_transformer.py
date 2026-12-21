import unittest

import torch
from structured_media import spatial_basis
from tile_transformer import TileFFN, tile_basis, windows, restore


class TileTests(unittest.TestCase):
    def test_basis_matches_synthesis(self):
        basis = spatial_basis()
        x = torch.randn(2, 256)
        patches = x @ tile_basis(basis / 8).T
        raster = patches.reshape(2, 4, 4, 3, 4, 4).permute(0, 3, 1, 4, 2, 5)
        expected = (x @ basis.flatten(1)).reshape(2, 3, 16, 16)
        torch.testing.assert_close(raster.reshape_as(expected), expected)
        torch.testing.assert_close(patches @ tile_basis(basis / 8), x, atol=1e-5, rtol=1e-5)

    def test_windows_round_trip_and_borders(self):
        for offset in (False, True):
            for h, w in ((1, 1), (2, 5), (7, 12)):
                x = torch.randn(3, h, w, 4, 4, 2)
                packed = windows(x, offset)
                actual = restore(packed, h, w, offset)
                torch.testing.assert_close(actual, x, atol=0, rtol=0)
                corner = x[0, 0, 0, 0, 0]
                torch.testing.assert_close(packed[0, 0], corner)

    def test_attention_crosses_only_neighbouring_cells(self):
        torch.manual_seed(63)
        for offset in (False, True):
            layer = TileFFN(spatial_basis() / 8, offset=offset)
            x = torch.randn(2, 4, 2, 4, 512, requires_grad=True)
            y = layer(x)
            self.assertEqual(y.shape, x.shape)
            y[0, 1, 0, 0].square().sum().backward()
            self.assertEqual(x.grad[1].count_nonzero(), 0)
            self.assertEqual(x.grad[0, (0, 2, 3)].count_nonzero(), 0)
            self.assertEqual(x.grad[0, 1, :, -1].count_nonzero(), 0)
            self.assertEqual(bool(x.grad[0, 1, 0, 1].norm() > 0), offset)
            for name, param in layer.named_parameters():
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.norm(), 0, name)
