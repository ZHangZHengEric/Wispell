import torch
from tiny_visual_codec import TinyVisualCodec


@torch.no_grad()
def test_tiny_isolation():
    torch.manual_seed(1981)
    x = torch.rand(2, 4, 3, 65, 91)
    for variant, planes, c in [("A", 4, 32), ("B", 4, 16), ("C", 2, 32), ("D", 4, 8)]:
        m = TinyVisualCodec(variant).eval()
        y, z = m(x)
        assert y.shape == x.shape and z.shape == (2, planes, 5, 6, c)
        changed = x.clone()
        changed[0, 2] = 0
        out, _ = m(changed)
        assert torch.equal(y[1], out[1])
        assert torch.equal(y[0, :2], out[0, :2])
        assert torch.equal(y[0, 3], out[0, 3]) == (variant != "C")
        im, zi = m(x[:, :1])
        assert im.shape == x[:, :1].shape and zi.shape == (2, 1, 5, 6, c)
        if variant != "C":
            torch.testing.assert_close(im, y[:, :1], rtol=0.0001, atol=0.0001)
