import torch
import unittest
from audit_flow_paths import paths, score
from conditional_media import ConditionalField


class FlowPaths(unittest.TestCase):
    def test_exact_euler(self):
        noise = torch.randn(3, 4, 4, 16)

        def fn(x, t):
            return x.sin() + t[:, None, None, None]

        class Toy:
            steps = 16

            def endpoint(self, ctx, x, t):
                return fn(x, t)

        out = dict(paths(fn, noise))
        torch.testing.assert_close(
            out[15]["euler"], ConditionalField.sample_endpoint_flow(Toy(), None, noise)
        )
        torch.testing.assert_close(out[1]["restart"], out[1]["euler"])
        t = noise.new_full((3,), 0.875)
        torch.testing.assert_close(
            out[14]["first_replay"], fn(torch.lerp(noise, out[0]["first"], 0.875), t)
        )
        self.assertGreater((out[14]["first_replay"] - out[14]["euler"]).norm(), 0)

    def test_error_identity(self):
        y, first, gt = torch.randn(3, 3, 5, 4)
        s = score(y, first, gt)
        self.assertAlmostEqual(
            s["sse"],
            float((gt - first).square().sum()) + s["correction"] - 2 * s["dot"],
            delta=0.0001,
        )
