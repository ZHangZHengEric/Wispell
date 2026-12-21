from copy import deepcopy
import unittest

import torch

from wave_ema import WaveEMA, apply_for_evaluation


class WaveEMATests(unittest.TestCase):
    def test_resume_is_identical_and_does_not_change_learning(self):
        torch.manual_seed(723)
        live = torch.nn.Linear(3, 2)
        ref = deepcopy(live)
        opt = torch.optim.AdamW(live.parameters(), lr=0.01)
        control = torch.optim.AdamW(ref.parameters(), lr=0.01)
        ema = WaveEMA(live, 1024, 0.8)
        expected = live.weight.detach().clone()
        for step in range(1025, 1033):
            x = torch.randn(4, 3)
            for net, optimizer in ((live, opt), (ref, control)):
                optimizer.zero_grad()
                net(x).square().mean().backward()
                optimizer.step()
            ema.update(step)
            expected = expected * 0.8 + 0.2 * live.weight.detach()
            if step == 1028:
                saved = deepcopy(ema.state_dict())
                resumed = WaveEMA(live, step, saved=saved)
            if step > 1028:
                resumed.update(step)
        for name, p in live.named_parameters():
            self.assertTrue(torch.equal(p, ref.state_dict()[name]))
            self.assertTrue(torch.equal(resumed.weights[name], ema.weights[name]))
            self.assertFalse(ema.weights[name].requires_grad)
        self.assertEqual(resumed.start, 1024)
        inference = deepcopy(live)
        apply_for_evaluation(inference, dict(step=1032, wave_ema=resumed.state_dict()))
        torch.testing.assert_close(inference.weight, expected)
        self.assertFalse(torch.equal(inference.weight, live.weight))

    def test_reject_misaligned_or_missing_state(self):
        head = torch.nn.Linear(2, 3)
        ema = WaveEMA(head, 1, 0.95)
        with self.assertRaises(ValueError):
            WaveEMA(head, 1, 1)
        with self.assertRaises(ValueError):
            ema.update(3)
        with self.assertRaises(ValueError):
            WaveEMA(head, 2, saved=ema.state_dict())
        with self.assertRaises(ValueError):
            WaveEMA(head, 1, 0.5, ema.state_dict())
        with self.assertRaises(ValueError):
            apply_for_evaluation(head, dict(step=1))
        with self.assertRaises(ValueError):
            apply_for_evaluation(head, dict(step=1, wave_ema=ema.state_dict()))
