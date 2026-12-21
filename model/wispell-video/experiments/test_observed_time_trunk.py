import unittest

import torch

from temporal_media import ObservedTimeTrunk


class ObservedTimeTrunkTest(unittest.TestCase):
    def test_depth_reads_route_individual_positions_without_future_data(self):
        torch.manual_seed(1981)
        trunk = ObservedTimeTrunk(attention_residuals=True)
        self.assertIsNone(trunk.scale)
        x = torch.randn(5, 2048, requires_grad=True)
        types = torch.tensor([3, 3, 0, 1, 2])
        with torch.no_grad():
            trunk.depth_reads.reads[-1].query.normal_(std=0.02)
        traces = []
        y = trunk(x, types, trace=traces)
        self.assertEqual([w.shape[0] for w in traces], [2, 3, 4, 5])
        weights = traces[-1][:, 0]
        torch.testing.assert_close(weights.sum(0), torch.ones(5))
        self.assertFalse(torch.allclose(weights[:, 0], weights[:, 1]))
        y[2, 10].backward()
        self.assertFalse(x.grad[3:].any())
        self.assertTrue(all(r.query.grad.norm() > 0 for r in trunk.depth_reads.reads))

    @torch.inference_mode()
    def test_cached_evaluation_matches_whole_sample_across_unequal_batches(self):
        torch.manual_seed(1981)
        data = torch.randn(9, 2048)
        types = torch.arange(9) % 4
        for depth_reads in (False, True):
            trunk = ObservedTimeTrunk(attention_residuals=depth_reads).eval()
            expected = trunk(data, types)
            cache = None
            chunks = []
            for offset, end in ((0, 4), (4, 5), (5, 9)):
                hidden, cache = trunk.forward_cached(
                    data[offset:end], types[offset:end], cache, offset
                )
                chunks.append(hidden)
            torch.testing.assert_close(torch.cat(chunks), expected, atol=3e-6, rtol=3e-5)
            self.assertFalse(torch.allclose(chunks[1], trunk(data[4:5], types[4:5])))

    def test_current_and_history_receive_gradients(self):
        torch.manual_seed(1981)
        trunk = ObservedTimeTrunk()
        observations = torch.randn(5, 2048, requires_grad=True)
        types = torch.tensor([0, 1, 2, 3, 0])
        hidden = trunk(observations, types)
        self.assertEqual(hidden.shape, observations.shape)
        grad = torch.autograd.grad(hidden[2, 11], observations)[0]
        self.assertTrue(torch.all(grad[:3].norm(dim=-1) > 0))
        self.assertFalse(grad[3:].any())

    def test_split_head_backward_matches_joint_objective(self):
        torch.manual_seed(1981)
        trunk = ObservedTimeTrunk()
        hidden = trunk(torch.randn(4, 2048), torch.arange(4))
        params = list(trunk.parameters())
        expected = torch.autograd.grad(
            hidden.square().mean(), params, retain_graph=True, allow_unused=True
        )
        proxy = hidden.detach().requires_grad_()
        for span in proxy.split([1, 3]):
            (span.square().sum() / hidden.numel()).backward()
        hidden.backward(proxy.grad)
        for param, gradient in zip(params, expected):
            torch.testing.assert_close(param.grad, gradient)


if __name__ == "__main__":
    unittest.main()
