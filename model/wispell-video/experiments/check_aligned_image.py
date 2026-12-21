"""CPU check of effective channel coverage and spatial correspondence for E."""

import torch
from aligned_image_trial import Aligned, ImageField


class Stub:
    def prepare_image(self, *args):
        return None


def check():
    torch.manual_seed(1981)
    reader = Aligned()
    head = type("Writer", (), {"image_out": Aligned(), "core": Stub()})()
    for h, w in [(7, 12), (12, 7), (8, 8), (2, 2), (36, 64)]:
        x = torch.randn(2, h, w, 256, requires_grad=True)
        c = reader(x)
        assert c.shape == (2, 2048)
        _, z = ImageField.prepare_image(head, c, h, w)
        assert z.shape == x.shape
        z.square().sum().backward()
        assert torch.isfinite(x.grad).all() and (x.grad != 0).all()
        if h * w <= 2048:
            a = torch.zeros_like(x)
            a[0, -1, -1, -1] = 1
            b = ImageField.prepare_image(head, reader(a), h, w)[1]
            assert b[0, -1, -1].abs().sum() > 0
            b[0, -1, -1] = 0
            assert not b.count_nonzero()
        print("ok", h, w)


if __name__ == "__main__":
    check()
