import unittest

import torch

from head_factorial_models import DiTField, grid, planes


class ImageReferencesTest(unittest.TestCase):
    def test_single_frame_history_reads_and_batch_isolation(self):
        torch.manual_seed(87)
        torch.set_num_threads(2)
        head = DiTField(128, d=64, depth=4)
        hidden = torch.randn(2, 2048)
        z = torch.randn(2, 5, 7, 256)
        refs = [
            torch.randn(2, h, w, 256, requires_grad=True) for h, w in [(3, 5), (6, 2)]
        ]
        t = torch.tensor([0.2, 0.7])

        def predict(images):
            return head(head.prepare_image(hidden, 5, 7, images), z, t, z)

        torch.testing.assert_close(grid(planes(z), 1), z)
        block = head.blocks[3]
        calls = []

        def record(module, inputs):
            calls.append(type(module).__name__)

        with (
            block.time.register_forward_pre_hook(record),
            block.history.register_forward_pre_hook(record),
        ):
            predict([])
            self.assertEqual(calls, [])
            y = predict(refs)
            self.assertEqual(len(calls), 2)
        self.assertEqual(y.shape, z.shape)
        y.square().mean().backward()
        for w in (block.time.qkv.weight, block.history.output.weight, *refs):
            self.assertGreater(w.grad.norm().item(), 0)
        with torch.no_grad():
            changed = [x.clone() for x in refs]
            changed[0][1].neg_()
            other = predict(changed)
            torch.testing.assert_close(y[0], other[0])
            self.assertGreater((y[1] - other[1]).abs().max().item(), 1e-6)
            self.assertGreater((y - predict(refs[::-1])).abs().max().item(), 1e-6)

        # Isolate the spatial read, whose output projection starts at zero.
        with torch.no_grad():
            block.time.out.weight.zero_()
            block.time.out.bias.zero_()
            torch.nn.init.normal_(block.history.output.weight, std=0.01)
            spatial = predict(refs)
            other = predict(changed)
            torch.testing.assert_close(spatial[0], other[0])
            self.assertGreater((spatial[1] - other[1]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
