import unittest

import torch
from torch import nn
from unittest.mock import patch

from audit_dit_body import reverse_frames
from aligned_heads import DirectCondition
from compare_dit_gain import SpatialEndpoint
from image_projection import Aligned
from still_and_sound import SharedVisualReconstructor
from audit_motion_gradients import temporal_sttd
from native_grid_dit import (
    CellReader,
    CellWriter,
    GridDiT,
    frame_matrix,
    native_history,
)
from wispell_video.picture_loss import (
    MS_STTD_SCALES,
    contrast_view,
    frame_tail_square,
    ms_sttd_chunk,
)


class GridTests(unittest.TestCase):
    def test_direct_codec_and_head_only_gradient_paths(self):
        torch.manual_seed(11)
        model = SharedVisualReconstructor()
        model.head = SpatialEndpoint(model.head)
        model.head.core = GridDiT(nn.Identity())
        model.head.core.blocks = model.head.core.blocks[:1]
        model.head.image_out = Aligned(4096)
        model.head.full_condition = True
        model.train_one_jump = False
        pixels = torch.randint(0, 256, (1, 32, 32, 3), dtype=torch.uint8)
        h = torch.randn(1, 4096, requires_grad=True)
        grid, pred, direct = model.reconstruct_image(
            pixels, block_condition=h, supervise_codec=True
        )
        target = pixels.permute(0, 3, 1, 2).float() / 255
        codec_loss = (direct - target).square().mean()
        weight = model.head.core.blocks[0].space.out.weight
        codec_grads = torch.autograd.grad(
            codec_loss,
            (weight, h, model.analysis),
            allow_unused=True,
            retain_graph=True,
        )
        self.assertEqual(codec_grads[:2], (None, None))
        self.assertGreater(codec_grads[2].norm().item(), 0)
        # Reuse this same prediction, requesting only the block weight's gradient.
        grid.backward(inputs=(weight,), retain_graph=True)
        self.assertGreater(weight.grad.norm().item(), 0)
        self.assertIsNone(h.grad)
        self.assertIsNone(model.analysis.grad)
        (pred - target).square().mean().backward()
        self.assertGreater(h.grad.norm().item(), 0)
        # A frozen generation head still passes the prediction loss to the trunk.
        model.requires_grad_(False).zero_grad(set_to_none=True)
        h.grad = None
        grid, pred = model.reconstruct_image(pixels, block_condition=h)
        (grid + (pred - target).square().mean()).backward()
        self.assertGreater(h.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_direct_condition_has_no_parameters_and_preserves_encoder_gradients(self):
        direct = DirectCondition()
        self.assertFalse(list(direct.parameters()))
        tokens = torch.randn(4, 4096, requires_grad=True)
        hidden = direct(tokens, torch.arange(4), trace={})
        self.assertIs(hidden, tokens)
        grad = torch.randn_like(hidden)
        hidden.backward(grad)
        torch.testing.assert_close(tokens.grad, grad)
        with self.assertRaises(ValueError):
            direct(tokens[:, :2048], torch.arange(4))

    def test_frame_order_and_separation(self):
        w = frame_matrix()
        torch.testing.assert_close(w @ w.T, torch.eye(256))
        x = torch.arange(4.0).view(4, 1).expand(-1, 256).flatten()
        torch.testing.assert_close(
            (w @ x).view(64, 4), torch.arange(4.0).expand(64, -1)
        )
        (rev,) = reverse_frames(None, (x,))
        torch.testing.assert_close(
            (w @ rev).view(64, 4), torch.arange(4.0).flip(0).expand(64, -1)
        )
        self.assertEqual(int(w.count_nonzero()), 256)

    def test_cell_packing_never_blends_positions(self):
        read = CellReader(nn.Identity())
        write = CellWriter()
        for h, w in [(7, 12), (12, 12), (2, 2)]:
            z = torch.randn(2, h, w, 256)
            packed = read(z)
            self.assertEqual(packed.shape, (2, 4096))
            result = write(packed, h, w)
            target = z.permute(0, 3, 1, 2).flatten(1).clone()
            target[:, 4096:] = 0
            torch.testing.assert_close(result.permute(0, 3, 1, 2).flatten(1), target)
            packed.unflatten(-1, (128, 32))[..., 16:] = 0
            target[:, 2048:] = 0
            out = write(packed, h, w)
            torch.testing.assert_close(out.permute(0, 3, 1, 2).flatten(1), target)

    def test_balanced_crop_has_identical_support_in_all_four_frames(self):
        read = CellReader(nn.Identity(), balanced=True)
        write = CellWriter(balanced=True)
        for h, w in [(7, 12), (12, 12), (2, 2)]:
            z = (
                torch.randn(1, h, w, 64, 1)
                .expand(-1, -1, -1, -1, 4)
                .reshape(1, h, w, 256)
            )
            code = read(z)
            for budget in (4096, 2048):
                if budget == 2048:
                    code.unflatten(-1, (128, 32))[..., 16:] = 0
                y = write(code, h, w).unflatten(-1, (64, 4))
                torch.testing.assert_close(y, y[..., 0:1].expand_as(y))
                self.assertEqual(y.count_nonzero(), min(z.numel(), budget))

    def test_native_history_does_not_pool(self):
        x = torch.zeros(3, 4, 112, 192, 3, dtype=torch.uint8)
        x[0, 1, 32, 16, 1] = 255
        with patch(
            "torch.nn.functional.adaptive_avg_pool2d", side_effect=AssertionError
        ):
            history, start = native_history(x, None)
        self.assertEqual(start, 0)
        self.assertEqual(history.shape, (2, 7, 12, 4, 768))
        self.assertEqual((history > 0).sum(), 1)
        self.assertEqual(history[0, 2, 1, 1, 256], 0.5)

    def test_temporal_loss_is_the_actual_sttd_term(self):
        x = torch.randn(8, 3, 8, 8, requires_grad=True)
        spatial = 0
        for s in MS_STTD_SCALES:
            y = contrast_view(x, s)
            spatial = spatial + sum(
                frame_tail_square(z)
                for z in (y, y.diff(dim=-1) * 0.5, y.diff(dim=-2) * 0.5)
            )
        r = ms_sttd_chunk(x, 8, 7) - spatial / (4 * len(MS_STTD_SCALES))
        t = temporal_sttd(x)
        torch.testing.assert_close(r, t)
        torch.testing.assert_close(
            torch.autograd.grad(r, x)[0], torch.autograd.grad(t, x)[0]
        )

    def test_objective_changes_loss_only_and_caps_endpoint_weight(self):
        model = SpatialEndpoint.__new__(SpatialEndpoint)
        nn.Module.__init__(model)
        model.endpoint = lambda prepared, state, t: torch.ones_like(state)
        u = torch.tensor([0.125, 0.625, 1.0])
        x = torch.zeros(3, 1, 1, 1)
        for flag, scale in [(False, [1.0, 1.0, 1.0]), (True, [4.0, 16.0, 256.0])]:
            model.velocity_objective = flag
            counts = torch.zeros(2, dtype=torch.long)
            error, pred = model.endpoint_loss(None, x, u, x, counts, False)
            torch.testing.assert_close(pred, torch.ones_like(x))
            torch.testing.assert_close(error.flatten(), torch.tensor(scale))
            self.assertEqual(counts.tolist(), [1, 3])

    def test_condition_cannot_reach_output_outside_first_attention(self):
        torch.manual_seed(17)
        model = GridDiT(nn.Identity(), separate_tokens=True)
        model.blocks = model.blocks[:2]
        nn.init.normal_(model.output.weight, std=0.01)
        x = torch.randn(2, 3, 4, 256, requires_grad=True)
        state = torch.randn_like(x, requires_grad=True)
        raw = torch.randn(2, 4096, requires_grad=True)

        def predict(z):
            return model((None, raw), z, state, torch.tensor([0.1, 0.3]))

        y = predict(x)
        for g in torch.autograd.grad(y.square().sum(), (x, state, raw)):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.norm().item(), 0)
        hook = model.blocks[0].space.out.register_forward_hook(
            lambda m, i, o: torch.zeros_like(o)
        )
        try:
            torch.testing.assert_close(predict(x), predict(x * 3), atol=0, rtol=0)
        finally:
            hook.remove()
        model.blocks = nn.ModuleList()
        torch.testing.assert_close(predict(x), predict(-x), atol=0, rtol=0)

    def test_grid_condition_and_state_gradients(self):
        torch.manual_seed(53)
        model = GridDiT(nn.Identity())
        # Use one spatial layer for this CPU gradient check.
        model.blocks = model.blocks[:1]
        x = torch.randn(1, 3, 5, 256, requires_grad=True)
        state = torch.randn_like(x, requires_grad=True)
        raw = torch.randn(1, 4096, requires_grad=True)
        y = model((None, raw), x, state, torch.tensor([0.4]))
        self.assertEqual(y.shape, x.shape)
        gradients = torch.autograd.grad(
            y.square().sum(), (x, state, raw, model.blocks[0].space.out.weight)
        )
        for g in gradients:
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.norm().item(), 0)
        self.assertGreater(gradients[2][:, 2048:].norm().item(), 0)
