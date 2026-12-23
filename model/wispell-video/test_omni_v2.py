import unittest
import torch
from unittest.mock import patch
from wispell_video.omni_v2 import Config, OmniV2


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)
        self.net = OmniV2(
            Config(
                width=64, read=32, queries=3, read_layers=2, dit=32, depth=2, audio=32
            )
        )

    def test_flow(self):
        m = self.net
        z = torch.randn(2, 4, 2, 3, 256, requires_grad=True)
        noise = torch.randn_like(z)
        t = torch.tensor([0.0, 0.8])
        c = torch.randn(2, 64)

        def velocity(state, time, prepared):
            torch.testing.assert_close(
                state, torch.lerp(noise, z, t[:, None, None, None, None])
            )
            return z.detach() - noise

        with patch.object(m.dit, "forward", side_effect=velocity) as head:
            loss, out = m.flow(c, z, t=t, noise=noise)
            self.assertEqual(loss.item(), 0)
            self.assertEqual(head.call_count, 1)
            torch.testing.assert_close(out, z)
        for steps in (1, 2, 4, 8, 16, 32):
            with patch.object(
                m.dit, "forward", return_value=z.detach() - noise
            ) as head:
                out, rgb = m.sample(c, (27, 43), 4, steps, noise=noise)
                self.assertEqual(head.call_count, steps)
                torch.testing.assert_close(out, z, atol=1e-5, rtol=1e-5)
                self.assertEqual(rgb.shape, (2, 4, 3, 27, 43))

    def test_history(self):
        m = self.net
        c = torch.randn(3, 64)
        z = torch.randn(3, 4, 2, 3, 256, requires_grad=True)
        noise = torch.randn_like(z)
        refs = [torch.randn(1, 1, 4, 2, 256, requires_grad=True)]

        def run(z):
            return m.dit(noise, torch.zeros(3), m.dit.prepare(c, z.shape, refs, z))

        out = run(z)
        dg, dr = torch.autograd.grad(out[1].square().mean(), (z, refs[0]))
        self.assertGreater(dr.norm(), 0)
        self.assertGreater(dg[0].norm(), 0)
        self.assertEqual(dg[1:].count_nonzero(), 0)
        for i in range(3):
            prefix = refs + ([z[:i]] if i else [])
            single = m.dit(
                noise[i : i + 1],
                torch.zeros(1),
                m.dit.prepare(c[i : i + 1], z[i : i + 1].shape, prefix),
            )
            torch.testing.assert_close(single[0], out[i], atol=2e-5, rtol=2e-5)
        a = torch.randn(3, 32, 64, requires_grad=True)
        y = m.sound(c, a)
        g = torch.autograd.grad(y[1].square().mean(), a)[0]
        self.assertGreater(g[0].norm(), 0)
        self.assertEqual(g[1:].count_nonzero(), 0)

    def test_audio_slots(self):
        from dataclasses import replace
        m = OmniV2(replace(self.net.config, width=4096, audio_slots=True))
        w = torch.randn(2, 4000)
        c, _, z = m.encode(wave=w)
        self.assertEqual(c.shape, (2, 4096))
        local = m.sound.local(c.view(2, 32, 128))
        torch.testing.assert_close(local, z, atol=1e-5, rtol=1e-5)
        v = torch.rand(2, 4, 3, 32, 32)
        mask = torch.ones_like(w, dtype=torch.bool)
        mask[1] = False
        c, _, z = m.encode(v, w, mask)
        torch.testing.assert_close(c[1], m.encode(v)[0][1])
        torch.testing.assert_close(m.sound.local(c[:1].view(1, 32, 128)), z[:1],
                                   atol=1e-5, rtol=1e-5)
        m.sound(c, z)[0].square().mean().backward()
        for p in (m.sound.join.weight, m.sound.local.weight, m.fuse.weight):
            self.assertGreater(p.grad.norm().item(), 0)

    def test_paired_dense_audio(self):
        from dataclasses import replace
        m = OmniV2(replace(self.net.config, width=4096, audio=64, paired_audio=True))
        w = torch.randn(2, 4000)
        c, _, z = m.encode(wave=w)
        self.assertIsNone(m.sound.join)
        self.assertIsNone(m.sound.local)
        self.assertNotEqual(m.sound.out.weight.data_ptr(), m.sound.compress.weight.data_ptr())
        torch.testing.assert_close(m.sound(c, z), z, atol=1e-5, rtol=1e-5)
        probe = torch.zeros_like(z)
        probe[0, 6, 0] = 1
        self.assertEqual(m.sound.condition(probe)[0].count_nonzero().item(), 4096)
        v = torch.rand(2, 4, 3, 32, 32)
        mask = torch.ones_like(w, dtype=torch.bool)
        mask[1] = False
        mixed, _, az = m.encode(v, w, mask)
        visual = m.encode(v)[0]
        torch.testing.assert_close(mixed[1], visual[1])
        expected = m.fuse(torch.cat([m.visual_norm(visual), m.sound.condition(az)], -1))
        torch.testing.assert_close(mixed[0], expected[0])
        m.sound(mixed, az)[0].square().mean().backward()
        for p in (m.sound.compress.weight, m.sound.out.weight, m.fuse.weight):
            self.assertGreater(p.grad.norm().item(), 0)

    def test_routes(self):
        m = self.net
        v = torch.rand(2, 4, 3, 31, 48)
        w = torch.randn(2, 4000, requires_grad=True)
        mask = torch.ones_like(w, dtype=torch.bool)
        mask[1] = False
        c, z, a = m.encode(v, w, mask)
        pure = m.encode(v)[0]
        torch.testing.assert_close(c[1], pure[1])
        torch.testing.assert_close(m.encode(v[:, :1])[0].shape, (2, 64))
        self.assertEqual(m.encode(wave=w)[0].shape, (2, 64))
        flow, y = m.flow(c, z)
        flow.backward(retain_graph=True)
        for part in [
            m.reader.queries,
            m.visual.analysis.weight,
            m.fuse.weight,
            m.audio.analysis.weight,
            *[b.mod.weight for b in m.dit.blocks],
        ]:
            self.assertTrue(torch.isfinite(part.grad).all())
            self.assertGreater(part.grad.norm(), 0)
        self.assertEqual(w.grad[1].count_nonzero(), 0)
        self.assertIsNone(m.visual.synthesis.weight.grad)
        rgb = m.decode(y, (31, 48))
        sound = m.audio.decode(m.sound(c, a))
        (rgb.square().mean() + sound.square().mean()).backward()
        self.assertGreater(m.visual.synthesis.weight.grad.norm(), 0)
        self.assertGreater(m.audio.synthesis.weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_compression_independent_of_pack_offset(self):
        z = torch.randn(3, 4, 2, 3, 256)
        whole = self.net.reader(z)
        separate = torch.cat([self.net.reader(row) for row in z.split(1)])
        torch.testing.assert_close(whole, separate, atol=1e-5, rtol=1e-5)

    def test_jump_state_and_target(self):
        m = self.net
        z = torch.randn(3, 1, 2, 2, 256, requires_grad=True)
        noise = torch.randn_like(z)
        t = torch.tensor([0.0, 0.5, 0.99])
        c = torch.randn(3, 64)
        velocities = [torch.randn_like(z, requires_grad=True) for _ in range(2)]
        calls = []

        def probe(state, time, prepared):
            calls.append((state, time, torch.is_grad_enabled()))
            return velocities[len(calls) - 1]

        with patch.object(m.dit, "forward", side_effect=probe):
            loss, end = m.flow(c, z, noise=noise, t=t, one_jump=True)
        self.assertEqual([x[2] for x in calls], [False, True])
        torch.testing.assert_close(calls[0][1], torch.zeros_like(t))
        torch.testing.assert_close(calls[1][1], t)
        u = t.view(3, 1, 1, 1, 1)
        state = noise + u * velocities[0]
        torch.testing.assert_close(calls[1][0], state)
        torch.testing.assert_close(end, state + (1 - u) * velocities[1])
        torch.testing.assert_close(
            loss, ((end - z) / (1 - u).clamp_min(1 / 16)).square().mean()
        )
        loss.backward()
        self.assertIsNone(velocities[0].grad)
        self.assertIsNone(z.grad)
        self.assertGreater(velocities[1].grad.norm(), 0)

    def test_jump_amp_and_distribution(self):
        m = self.net
        t = m.sample_time(torch.empty(100000), True)
        self.assertAlmostEqual(float((t == 0).float().mean()), 0.25, delta=0.005)
        self.assertAlmostEqual(float(t[t > 0].mean()), 0.5, delta=0.005)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            c, z, _ = m.encode(torch.rand(2, 4, 3, 32, 32))
            loss, _ = m.flow(c, z, one_jump=True)
        loss.backward()
        for p in (
            m.reader.queries,
            m.dit.blocks[0].mod.weight,
            m.dit.blocks[-1].mod.weight,
            m.dit.out[-1].weight,
        ):
            self.assertGreater(p.grad.norm(), 0)


class LayerwiseConditionTest(unittest.TestCase):
    def test_shared_init_and_independent_slices(self):
        from dataclasses import replace

        cfg = Config(width=64, read=32, queries=3, read_layers=2, dit=32, depth=3, audio=32)
        torch.manual_seed(1981)
        old = OmniV2(cfg)
        torch.manual_seed(1981)
        new = OmniV2(replace(cfg, layerwise_condition=True))
        for key, p in old.named_parameters():
            q = new.get_parameter(key)
            if key.startswith("dit.semantic.1."):
                q = q[:cfg.dit]
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        code = torch.randn(2, cfg.width, requires_grad=True)
        z = torch.randn(2, 1, 2, 3, 256)
        t = torch.tensor([0.0, 0.5])
        semantic = new.dit.prepare(code, z.shape)[0]
        self.assertEqual(semantic.shape, (cfg.depth, 2, cfg.dit))
        self.assertFalse(torch.equal(semantic[0], semantic[1]))
        first = torch.autograd.grad(semantic[0].sum(), new.dit.semantic[1].weight)[0]
        self.assertEqual(first[cfg.dit:].count_nonzero(), 0)
        loss, _ = new.flow(code, z, one_jump=True, t=t)
        loss.backward()
        grad = new.dit.semantic[1].weight.grad.reshape(cfg.depth, -1)
        self.assertTrue((grad.norm(dim=-1) > 0).all())
        self.assertGreater(code.grad.norm().item(), 0)
        with torch.no_grad():
            packed = new.dit.semantic[1]
            packed.weight.copy_(old.dit.semantic[1].weight.repeat(cfg.depth, 1))
            packed.bias.copy_(old.dit.semantic[1].bias.repeat(cfg.depth))
            for frames in (1, 4):
                state = z.expand(-1, frames, -1, -1, -1)
                prev = old.dit(state, t, old.dit.prepare(code, state.shape))
                now = new.dit(state, t, new.dit.prepare(code, state.shape))
                torch.testing.assert_close(prev, now, atol=1e-5, rtol=1e-5)
