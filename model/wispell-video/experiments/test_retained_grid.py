import unittest
import torch

from audit_retained_grid import augmented


class InformationTest(unittest.TestCase):
    def test_preserve_received_values_and_rank_within_each_block(self):
        received = torch.tensor([[0.0, 7.0, 0.0], [0.0, 0.0, -3.0]])
        original = torch.tensor([[2.0, 9.0, -5.0], [1.0, -0.5, -8.0]])
        torch.testing.assert_close(augmented(received, original, 0), received)
        torch.testing.assert_close(
            augmented(received, original, 1),
            torch.tensor([[0.0, 7.0, -5.0], [1.0, 0.0, -3.0]]),
        )
        torch.testing.assert_close(
            augmented(received, original, 3),
            torch.tensor([[2.0, 7.0, -5.0], [1.0, -0.5, -3.0]]),
        )
