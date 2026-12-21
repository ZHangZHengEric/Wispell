import unittest
from types import SimpleNamespace
import torch
from torch import nn
from aligned_heads import PackedAV
from lift_heads import lift_pair
from motion_condition import (
    encode_motion,
    install_motion,
    layout,
    ordered,
    interleave,
    transmit,
    receive,
    predictor,
)
from sparse_heads import PairReader, PairWriter
from rank_condition import (
    fit_trajectory, install_rank, pack_shift, trajectory_shifts, unpack_shift,
)
from structured_media import spatial_basis


class MotionTests(unittest.TestCase):
    def test_trajectory_budget_and_mixed_markers(self):
        for h, w in ((7, 12), (12, 12)):
            net = example()
            install_rank(net)
            present = torch.tensor([True, False] * 3)
            data = net.reader(torch.randn(6, h, w, 256), present)
            d = torch.randint(-15, 16, (6, 4, 2, h, w)).float()
            d[:, :, 0] = torch.arange(1, 5).view(1, 4, 1, 1) * 3
            q = fit_trajectory(d)
            self.assertTrue((q[:, 0] == 48).all())
            plain = data[:2]
            full = pack_shift(data, d, present)[2:4]
            linear = pack_shift(data, q, present, trajectory=True)[4:]
            wire = torch.cat([plain, full, linear]).bfloat16().float()
            message = net.fusion(wire, torch.randn(6, 2048))
            visual = torch.where(present[:, None], net.fusion.picture(message), wire)
            received, shifts = unpack_shift(visual, h, w, allow_trajectory=True)
            torch.testing.assert_close(shifts[:2], d[:2] * 0)
            torch.testing.assert_close(shifts[2:4], d[2:4])
            torch.testing.assert_close(shifts[4:], trajectory_shifts(q[4:]))
            for i, av in enumerate(present):
                groups = 128 if h * w <= 128 else 256
                def ranks(c):
                    block = c[i].reshape(128, 32)
                    return (block[:, :16] if av else block).reshape(groups, -1).T.flatten()
                expected = ranks(data).clone()
                if i >= 2:
                    expected[-(1 + (8 if i < 4 else 2) * h * w):] = 0
                torch.testing.assert_close(ranks(received), expected, rtol=0, atol=0)

    def test_trajectory_cannot_increase_encoder_distortion(self):
        net = example()
        install_rank(net)
        head = net.visual.head
        prev = torch.randn(2, 7, 12, 256, requires_grad=True)
        z = torch.randn(2, 7, 12, 1024, requires_grad=True)
        present = torch.tensor([True, False])
        def trial():
            code = encode_motion(net, z, prev, present)
            packet = torch.where(present[:, None], net.fusion.picture(code), code)
            return (layout(head, packet, prev) - z.detach()).square().flatten(1).sum(1)
        with torch.no_grad():
            baseline = trial()
        head.trajectory = True
        error = trial()
        self.assertTrue((error <= baseline * 1.000001).all())
        error[0].backward()
        self.assertEqual(z.grad[1].count_nonzero(), 0)
        for p in (net.compress.weight, net.reader.proj.weight, head.writer.proj.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)

    def test_rank_payload_has_no_free_offsets_or_cross_modal_leakage(self):
        for h, w in [(7, 12), (12, 12)]:
            net = example()
            install_rank(net)
            present = torch.tensor([True, False])
            data = net.reader(torch.randn(2, h, w, 256), present)
            shifts = torch.randint(-15, 16, (2, 4, 2, h, w)).float()
            for moved in (False, True):
                wire = pack_shift(data, shifts, present) if moved else data
                self.assertEqual(wire.shape, (2, 4096))
                message = net.fusion(wire, torch.randn(2, 2048))
                decoded = torch.where(
                    present[:, None], net.fusion.picture(message), wire
                )
                got, d = unpack_shift(decoded.bfloat16().float(), h, w)
                torch.testing.assert_close(d, shifts if moved else shifts * 0)
                for i, width in enumerate((2048, 4096)):

                    def payload(x):
                        if width == 2048:
                            return x[i].view(128, 32)[:, :16].flatten()
                        return x[i]

                    groups = 128 if h * w <= 128 else 256
                    expect = payload(data).reshape(groups, -1).T.flatten().clone()
                    if moved:
                        expect[-(1 + 8 * h * w) :] = 0
                    actual = payload(got).reshape(groups, -1).T.flatten()
                    torch.testing.assert_close(actual, expect, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            pack_shift(data, torch.zeros(2, 4, 2, 16, 16), present)

    def test_rank_motion_end_to_end(self):
        net = example()
        install_rank(net)
        head = net.visual.head
        prev = torch.randn(2, 7, 12, 256, requires_grad=True)
        z = torch.randn(2, 7, 12, 1024, requires_grad=True)
        present = torch.tensor([True, False])
        code = encode_motion(net, z, prev, present)
        packet = torch.where(present[:, None], net.fusion.picture(code), code)
        pred = layout(head, packet, prev)
        repeated, cells = layout(head, packet, prev, return_cells=True)
        torch.testing.assert_close(repeated, pred, rtol=0, atol=0)
        self.assertEqual(cells.shape, (2, 7, 12, 256))
        self.assertTrue((cells[0] != 0).sum() <= 128 * 12)
        grad = torch.autograd.grad(
            pred[0].square().mean(),
            (
                z,
                prev,
                net.compress.weight,
                net.reader.proj.weight,
                head.writer.proj.weight,
                head.expand.weight,
            ),
        )
        self.assertEqual(grad[0][1].count_nonzero(), 0)
        self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grad))
        with torch.no_grad():
            z.fill_(float("nan"))
            torch.testing.assert_close(pred, layout(head, packet, prev))

    def test_wire(self):
        for h, w in [(7, 12), (12, 12)]:
            t = torch.randn(2, 4096).bfloat16().float()
            d = torch.randint(-15, 16, (2, 4, 2, h, w)).float()
            net = example()
            net.fusion.expand.gain.data.fill_(2.0)
            for shift in (None, d):
                packet = transmit(t, shift).bfloat16().float()
                n = 2 if shift is None else 2 + 8 * h * w
                self.assertEqual(packet.shape, t.shape)
                p, r = receive(packet, h, w)
                target = torch.zeros_like(d) if shift is None else d
                torch.testing.assert_close(r, target)
                expected = ordered(t).clone()
                expected[:, 4096 - n :] = 0
                torch.testing.assert_close(p, interleave(expected))
                mixed = net.fusion(packet, torch.randn(2, 2048))
                visual = net.fusion.picture(mixed)
                p, r = receive(visual, h, w)
                torch.testing.assert_close(r, target)
                expected[:, 2048 - n :] = 0
                expected[:, ::2] *= 2
                torch.testing.assert_close(p, interleave(expected))

    def test_exact_identity(self):
        prev = torch.randn(2, 7, 12, 256)
        z = predictor(prev, torch.zeros(2, 4, 2, 7, 12), spatial_basis() / 8)
        torch.testing.assert_close(z, prev.repeat(1, 1, 1, 4))

    def test_trainable(self):
        net = example()
        z = torch.randn(2, 7, 12, 1024, requires_grad=True)
        prev = torch.randn(2, 7, 12, 256, requires_grad=True)
        mask = torch.tensor([True, False])
        code = encode_motion(net, z, prev, mask)
        packet = torch.where(mask[:, None], net.fusion.picture(code), code)
        pred = layout(net.visual.head, packet, prev)
        loss = pred[0].square().mean()
        grad = torch.autograd.grad(
            loss,
            (
                z,
                prev,
                net.compress.weight,
                net.reader.proj.weight,
                net.visual.head.expand.weight,
                net.fusion.expand.gain,
            ),
        )
        self.assertEqual(grad[0][1].count_nonzero(), 0)
        self.assertTrue(all(g.norm() > 0 for g in grad))

    def test_cannot_use_future(self):
        net = example()
        x = torch.randn(1, 7, 12, 1024)
        prev = torch.randn(1, 7, 12, 256)
        code = encode_motion(net, x, prev, torch.tensor([True])).detach()
        y = layout(net.visual.head, net.fusion.picture(code), prev)
        x.fill_(float("nan"))
        torch.testing.assert_close(
            y, layout(net.visual.head, net.fusion.picture(code), prev)
        )
        self.assertTrue(torch.isfinite(y).all())


def example():
    c = nn.Linear(1024, 256, bias=False)
    head = nn.Module()
    head.writer = PairWriter()
    head.expand = nn.Linear(256, 1024, bias=False)
    read, write = lift_pair(torch.eye(256))
    with torch.no_grad():
        c.weight.copy_(read)
        head.expand.weight.copy_(write)
    v = SimpleNamespace(analysis=spatial_basis() / 8, head=head)
    net = SimpleNamespace(
        visual=v, reader=PairReader(), compress=c, fusion=PackedAV(torch.arange(2048))
    )
    install_motion(net)
    return net
