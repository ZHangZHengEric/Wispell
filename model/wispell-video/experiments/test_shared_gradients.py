import unittest

import torch

from audit_shared_gradients import add_gradients, geometry, separate_sound


class SharedGradientTests(unittest.TestCase):
    def test_direct_and_waveform_gradients_recover_weighted_total(self):
        a = torch.tensor([2.0, 1.0], requires_grad=True)
        groups = dict(codec=(a,))
        cfg = dict(audio_weight=0.4, audio_direct_weight=3.0)
        for chosen in (True, False):
            store = dict(codec={})
            term = a.square().sum()
            direct = -a.sum() if chosen else a.new_zeros(())
            separate_sound(store, {3: term, 5: direct}, groups, cfg)
            self.assertEqual("direct" in store["codec"], chosen)
            torch.testing.assert_close(
                sum(store["codec"].values()), 0.4 * (2 * a - 3 * int(chosen))
            )
            self.assertIsNone(a.grad)

    def test_negative_cosine_need_not_reverse_either_update(self):
        g = geometry(dict(a=torch.tensor([1.0, 0.0]), b=torch.tensor([-0.5, 1.0])))
        self.assertLess(g["cos/a/b"], 0)
        self.assertGreater(g["retained/a"], 0)
        self.assertGreater(g["retained/b"], 0)

    def test_reversal_and_no_signal(self):
        g = geometry(
            dict(a=torch.tensor([1.0]), b=torch.tensor([-3.0]), c=torch.zeros(1))
        )
        self.assertEqual(g["retained/a"], -2)
        self.assertGreater(g["retained/b"], 0)
        self.assertNotIn("norm/c", g)

    def test_observation_preserves_grad_and_sums_weighted_contributions(self):
        a, b = (torch.tensor([x], requires_grad=True) for x in (3.0, 5.0))
        groups = dict(codec=(a, b))
        store = dict(codec={})
        add_gradients(store, a.square(), groups, "image", {"codec": 0.25}, False)
        add_gradients(store, 2 * b, groups, "image", {}, False)
        torch.testing.assert_close(store["codec"]["image"], torch.tensor([1.5, 2.0]))
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)
