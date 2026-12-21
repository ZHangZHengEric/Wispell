import unittest
import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA test")
class RowTest(unittest.TestCase):
    def test_gradient(self):
        from wispell.row_ce import row_ce
        from transformers.loss.loss_utils import ForCausalLMLoss

        torch.manual_seed(44)
        for dtype in [torch.bfloat16, torch.float32]:
            x = torch.randn(
                3, 97, 16384, device="cuda", dtype=dtype, requires_grad=True
            )
            y = torch.randint(16384, (3, 97), device="cuda")
            y[:, ::11] = -100
            for n in (None, torch.tensor(500, device="cuda")):
                a = ForCausalLMLoss(x, y, 16384, num_items_in_batch=n)
                b = row_ce(x, y, n)
                ga, gb = [torch.autograd.grad(loss * 0.7, x)[0] for loss in (a, b)]
                print(dtype, a.item(), b.item(), (ga - gb).abs().max().item())
                torch.testing.assert_close(a, b, rtol=1e-6, atol=2e-6)
                torch.testing.assert_close(
                    ga, gb, rtol=0.008 if dtype == torch.bfloat16 else 1e-5, atol=1e-9
                )
                self.assertTrue((gb[:, -1] == 0).all())
