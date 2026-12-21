"""No external data or GPU required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from conditional_media import ConditionalField
import train_mixed_reconstruction as mixed


class Echo(nn.Module):
    def forward(self, context, state, t, seed):
        assert not seed.any()
        return state * 10


class ConditionalTests(unittest.TestCase):
    def test_grid_is_not_canceled(self):
        model = ConditionalField.__new__(ConditionalField)
        nn.Module.__init__(model)
        model.core = Echo()
        x = torch.randn(2, 3, 4, 256)
        prepared = (None, torch.zeros_like(x))
        # Two Euler steps, denoiser output = x/2.
        torch.testing.assert_close(model.sample_endpoint_flow(prepared, x), x * 0.375)
        for jump in [True, False]:
            count = torch.zeros(2, dtype=torch.long)
            loss, clean = model.endpoint_loss(
                prepared, x, torch.tensor([0.1, 1.0]), torch.ones_like(x), count, jump
            )
            self.assertEqual(count.tolist(), [1, 2])
            torch.testing.assert_close(clean[0], x[0] / 2)
            self.assertTrue(torch.isfinite(loss).all())

    def test_spatial_defaults_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(mixed, "main") as run:
            args = [
                "--temporal",
                "--image",
                "img",
                "--music",
                "wav",
                "--video",
                "vid",
                "--out",
                tmp,
            ]
            mixed.cli(args + ["--spatial-code"])
            self.assertTrue(run.call_args.args[0].conditional_flow)
            self.assertTrue(run.call_args.args[0].one_jump)
            mixed.cli(args + ["--spatial-code", "--no-one-jump"])
            self.assertFalse(run.call_args.args[0].one_jump)
            for new in (False, True):
                config = {"spatial_code": True, "one_jump": True}
                if new:
                    config["conditional_flow"] = "aligned-image-endpoint-v1"
                    config.pop("one_jump")
                torch.save(dict(config=config), Path(tmp) / "checkpoint.pt")
                mixed.cli(args + ["--resume"])
                self.assertEqual(run.call_args.args[0].conditional_flow, new)
                self.assertEqual(run.call_args.args[0].one_jump, not new)
