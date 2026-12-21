"""Regression checks for the continuous, shared audiovisual token."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from dense_av import ContinuousReader, ContinuousWriter, DenseAV, layout, observe


class DenseAVTest(unittest.TestCase):
    def test_both_outputs_use_all_shared_coordinates(self):
        torch.manual_seed(25)
        fusion = DenseAV()
        video = torch.randn(2, 4096, requires_grad=True)
        audio = torch.randn(2, 2048, requires_grad=True)
        shared = fusion(video, audio)
        self.assertEqual(fusion.encode.in_features, 8192)
        self.assertEqual(shared.shape, (2, 4096))
        self.assertEqual(fusion.sound(shared).shape, (2, 2048))
        writer = ContinuousWriter()
        for output in (writer(shared, 9, 12), fusion.sound(shared)):
            for grad in torch.autograd.grad(output[0].square().mean(),
                                            (shared, video, audio), retain_graph=True):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue(grad[0].ne(0).all())
                self.assertEqual(grad[1].count_nonzero(), 0)

    def test_mixed_rows_use_mask_and_keep_silent_path(self):
        torch.manual_seed(93)
        net = SimpleNamespace(
            reader=SimpleNamespace(av=ContinuousReader()),
            sound=SimpleNamespace(encode_blocks=lambda w: w.reshape(1, 2, 2048)),
            fusion=DenseAV(), compress=nn.Linear(1024, 256),
        )
        head = SimpleNamespace(av_writer=ContinuousWriter(), expand=nn.Linear(256, 1024))
        for h, w in [(4, 7), (7, 4), (5, 5)]:
            z = torch.randn(2, h, w, 1024)
            prev = torch.randn(2, h, w, 256)
            wave = torch.randn(1, 4096, requires_grad=True)
            valid = torch.arange(4096)[None] < 2030
            mask = valid.reshape(2, -1).any(-1)
            silent = torch.randn(1, 4096)
            with patch("motion_condition.encode_motion", return_value=silent):
                code = observe(net, z, prev, wave, valid, mask)
            torch.testing.assert_close(code[1:], silent)
            with patch("motion_condition.layout", return_value=z[1:]):
                decoded = layout(head, code, prev, mask[:, None])
            self.assertEqual(decoded.shape, z.shape)
            torch.testing.assert_close(decoded[1:], z[1:])
            grad = torch.autograd.grad(decoded[0].square().mean(), wave)[0]
            self.assertGreater(grad[valid].norm(), 0)
            self.assertEqual(grad[~valid].count_nonzero(), 0)
