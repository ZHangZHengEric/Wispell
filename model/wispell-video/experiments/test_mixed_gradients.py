"""Four CPU ranks check the same conditional gradient synchronization as the GPU trainer."""

import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train_mixed_reconstruction import (
    audio_coefficient_loss,
    direct_audio_waveform,
    direct_spans,
    shared_codec_positions,
    audio_terms,
    audio_windows,
    measure_fusion_gradients,
    sync_gradients,
    WINDOWS,
)
from still_and_sound import masked_audio_objective, PatchAudioReconstructor


def distributed_case(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=4
    )
    try:
        shared, vision, sound, unused = [
            torch.nn.Parameter(torch.ones(())) for _ in range(4)
        ]
        # One visual target and six audio targets, distributed unevenly over four ranks.
        if rank == 0:
            (4 * 2 * shared * vision).backward()
        else:
            (4 * (rank / 6) * 5 * shared * sound).backward()
        sync_gradients([shared, vision, sound, unused], "cpu")
        torch.testing.assert_close(
            torch.stack([shared.grad, vision.grad, sound.grad]),
            torch.tensor([7.0, 2.0, 5.0]),
        )
        assert unused.grad is None
    finally:
        dist.destroy_process_group()


class MixedGradientsTest(unittest.TestCase):
    def test_grid_only_updates_head_while_picture_reaches_condition(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from train_mixed_reconstruction import span_losses

        def run(local):
            head = torch.nn.Linear(1, 1, bias=False)
            head.weight.data.fill_(3)
            condition = torch.tensor([[2.0]], requires_grad=True)
            decoder = torch.tensor(0.5, requires_grad=True)

            def reconstruct(x, **kwargs):
                grid = head(kwargs["block_condition"])
                return grid.square().mean(), grid * decoder

            net = SimpleNamespace(visual=SimpleNamespace(head=head), reconstruct_image=reconstruct)
            with (
                patch("train_mixed_reconstruction.rgb", return_value=torch.ones(1, 1)),
                patch("torch.autocast", return_value=nullcontext()),
            ):
                losses = span_losses(
                    net, None, ("image", None, 0, 1, None, None), [], (1, 3), 0,
                    1, "cpu", 1, loaded=(torch.ones(1), None, None, None),
                    condition=condition, endpoint_loss="rgb_mse",
                    local_grid_scale=2 if local else None,
                )
            (losses.sum() * 2).backward()
            return losses.detach(), head.weight.grad, condition.grad, decoder.grad

        original, local = run(False), run(True)
        for i in (0, 1, 3):
            torch.testing.assert_close(local[i], original[i])
        self.assertEqual(original[2].item(), 21.0)
        self.assertEqual(local[2].item(), 3.0)

    def test_draw_is_invariant_to_pack_and_rank_boundaries(self):
        n = 4 * 12 * 13
        entire = shared_codec_positions(0, n, 1981)
        split = {
            i + j for i in range(0, n, 12) for j in shared_codec_positions(i, 12, 1981)
        }
        self.assertEqual(entire, split)
        self.assertEqual(sorted(pos // 8 for pos in split), list(range(n // 8)))
        self.assertEqual(len(shared_codec_positions(0, 128, 1981)), 16)
        self.assertNotEqual(entire, shared_codec_positions(0, n, 1982))

    def test_one_av_draw_supervises_both_modalities(self):
        valid = torch.tensor([[False] * 4 + [True, True, False, False]])
        items = [
            ("image", {}, 0, 1, None, None),
            ("video", {}, 0, 2, None, valid),
            ("music", {}, 0, 1, None, torch.ones(1, 4, dtype=torch.bool)),
        ]
        spans, counts = direct_spans(items, {0, 1, 2, 3})
        self.assertEqual(spans, [[0], [0, 1], [0]])
        self.assertEqual(counts, [1, 1, 1, 1, 6])
        self.assertEqual(direct_spans(items, {2})[1], [0, 0, 1, 0, 2])
        self.assertEqual(direct_spans(items, set())[1], [0] * 5)

    def test_direct_audio_masks_padding_and_trains_both_codec_matrices(self):
        torch.manual_seed(2026)
        codec = PatchAudioReconstructor()
        w = torch.randn(1, 4000)
        valid = torch.ones_like(w, dtype=torch.bool)
        valid[:, 20:140] = False
        a = direct_audio_waveform(codec, w, valid)
        b = direct_audio_waveform(codec, w.masked_fill(~valid, 42), valid)
        torch.testing.assert_close(a, b)
        (a - w).abs().masked_select(valid).mean().backward()
        self.assertGreater(codec.analysis.weight.grad.norm().item(), 0)
        self.assertGreater(codec.synthesis.weight.grad.norm().item(), 0)

    def test_audio_coefficients_fit_real_decoder_inputs_only(self):
        synthesis = torch.tensor(
            [[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]], requires_grad=True
        )
        # Two complete patches, then a partly missing one. The third coordinate
        # of each sample is outside the decoder's column space.
        target = torch.tensor(
            [[4.0, -1.0, 10.0, 2.0, 3.0, -8.0, 6.0, 7.0, 0.0]], requires_grad=True
        )
        valid = torch.tensor([[True] * 6 + [True, False, True]])
        codes = torch.zeros(1, 3, 2, requires_grad=True)
        inv = torch.linalg.pinv(synthesis.detach())
        loss = audio_coefficient_loss(codes, target, valid, inv, 2)
        torch.testing.assert_close(loss, torch.tensor(1.75))
        loss.backward()
        torch.testing.assert_close(
            codes.grad, torch.tensor([[[-0.25, 0.25], [-0.25, -0.25], [0.0, 0.0]]])
        )
        self.assertIsNone(target.grad)
        self.assertIsNone(synthesis.grad)

    def test_missing_heads_match_global_reference(self):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(distributed_case, args=(d + "/store",), nprocs=4, join=True)

    def test_audio_masks_and_probe_leave_main_backward_unchanged(self):
        x = torch.randn(1, 8000, requires_grad=True)
        target = torch.randn_like(x)
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[:, 2340:3311] = False
        counts = [
            0,
            0,
            0,
            int(valid.sum()),
            *(int(audio_windows(valid, w).sum()) for w in WINDOWS),
            0,
        ]
        a = audio_terms(x, target, valid, counts)
        ref, _ = masked_audio_objective(x, target, valid)
        torch.testing.assert_close(a, ref)
        (ga,) = torch.autograd.grad(a, x)
        (gr,) = torch.autograd.grad(ref, x)
        torch.testing.assert_close(ga, gr)
        w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        zero = w.new_zeros(())
        vals = torch.stack((w[0], w[1], zero, -w.sum()))
        probe = measure_fusion_gradients(vals, 2.0, w)
        self.assertIsNone(w.grad)
        torch.testing.assert_close(
            probe[:3], torch.tensor([2.0**0.5, 2.0 * 2.0**0.5, -1.0])
        )
        (vals[:3].sum() + 2 * vals[3]).backward()
        torch.testing.assert_close(w.grad, -torch.ones_like(w))


if __name__ == "__main__":
    unittest.main()
