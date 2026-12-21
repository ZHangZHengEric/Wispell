"""Regressions for audio availability and the common AV condition."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from wispell_video.model import SAMPLES
from still_and_sound import (
    JointAVReconstructor,
    DenseAVFusion,
    PatchAudioReconstructor,
    masked_audio_objective,
)


class JointAVTest(unittest.TestCase):
    def test_audio_patch_uses_one_condition_per_block_and_streams_exactly(self):
        branch = PatchAudioReconstructor()
        wave = torch.randn(2, 3 * SAMPLES)
        h = branch.encode_condition(wave)
        self.assertEqual(h.shape, (2, 3, 2048))
        recon, _ = branch(wave)
        streamed = torch.cat(
            [branch(chunk)[0] for chunk in wave.split(SAMPLES, -1)], -1
        )
        torch.testing.assert_close(recon, streamed)
        torch.testing.assert_close(recon, branch.decode_condition(h))
        torch.testing.assert_close(
            branch.decode_condition(torch.zeros_like(h)), torch.zeros_like(wave)
        )
        (recon - wave).abs().mean().backward()
        for parameter in branch.parameters():
            self.assertGreater(parameter.grad.norm().item(), 0)

    def test_default_fusion_reads_only_the_shared_vector(self):
        with patch(
            "still_and_sound.SharedVisualReconstructor", return_value=nn.Module()
        ):
            net = JointAVReconstructor()
        self.assertIsInstance(net.fusion, DenseAVFusion)
        fusion = DenseAVFusion(8)
        v, a = (
            torch.randn(2, 8, requires_grad=True),
            torch.randn(2, 8, requires_grad=True),
        )
        inputs = []

        def hook(module, args):
            inputs.append(args[0])

        with (
            fusion.picture.register_forward_pre_hook(hook),
            fusion.sound.register_forward_pre_hook(hook),
        ):
            pic, sound = fusion(v, a)
        self.assertIs(inputs[0], inputs[1])
        self.assertEqual(inputs[0].shape, (2, 8))
        for output in (pic, sound):
            for g in torch.autograd.grad(output.sum(), (v, a), retain_graph=True):
                self.assertGreater(g.norm().item(), 0)

    def test_reserved_audio_is_the_same_waveform_path_as_music(self):
        with patch(
            "still_and_sound.SharedVisualReconstructor", return_value=nn.Module()
        ):
            net = JointAVReconstructor("patch256")
        clip = torch.randint(255, (3, 4, 64, 64, 3), dtype=torch.uint8)
        wave = torch.randn(1, 2 * SAMPLES)
        visual = torch.randn(2, 2048)
        net.visual.condition = Mock(return_value=visual)
        net.visual.forward = Mock(
            side_effect=lambda *a, block_condition, **kw: (
                block_condition,
                block_condition,
            )
        )
        shared, _, decoded = net(clip, wave, torch.ones_like(wave, dtype=torch.bool), 7)
        torch.testing.assert_close(shared[:, :1792], visual[:, :1792])
        torch.testing.assert_close(shared[:, 1792:], net.sound.encode_blocks(wave)[0])
        torch.testing.assert_close(decoded, net.sound(wave)[0])

    def test_audio_losses_ignore_unobserved_samples(self):
        wave = torch.randn(1, 2 * SAMPLES)
        target = torch.randn_like(wave)
        valid = torch.ones_like(wave, dtype=torch.bool)
        valid[:, 2200:4500] = False
        pred = wave.requires_grad_()
        loss, _ = masked_audio_objective(pred, target, valid)
        loss.backward()
        self.assertEqual(pred.grad[~valid].abs().max().item(), 0)
        changed, _ = masked_audio_objective(
            pred.detach().masked_fill(~valid, 10),
            target.masked_fill(~valid, -30),
            valid,
        )
        torch.testing.assert_close(loss, changed)

    def test_both_heads_read_same_condition_and_missing_track_skips_sound(self):
        # Use real audio modules and observe the visual condition at the DiT call boundary.
        with patch(
            "still_and_sound.SharedVisualReconstructor", return_value=nn.Module()
        ):
            net = JointAVReconstructor(fusion="add")
        width = net.sound.audio_dims
        visual = torch.randn(2, width, requires_grad=True)
        self.assertEqual(width, 2048)
        net.visual.condition = Mock(return_value=visual)
        net.visual.forward = Mock(
            side_effect=lambda *a, block_condition, **kw: (
                block_condition,
                block_condition,
            )
        )
        clip = torch.randint(255, (3, 4, 64, 64, 3), dtype=torch.uint8)
        wave = torch.zeros(1, 2 * SAMPLES)
        valid = torch.ones_like(wave, dtype=torch.bool)
        valid[:, :SAMPLES] = False
        with patch.object(
            net.sound, "decode_blocks", wraps=net.sound.decode_blocks
        ) as dec:
            shared, _, sound = net(clip, wave, valid, 7)
            torch.testing.assert_close(shared, dec.call_args.args[0][0])
            torch.testing.assert_close(shared[:1], visual[:1])
            self.assertTrue(sound.requires_grad)
            sound[:, SAMPLES:].sum().backward()
            self.assertGreater(visual.grad[1:].norm().item(), 0)
            same, _, missing = net(clip, wave, torch.zeros_like(valid), 7)
            self.assertIsNone(missing)
            self.assertIs(same, visual)
            self.assertEqual(dec.call_count, 1)


if __name__ == "__main__":
    unittest.main()
