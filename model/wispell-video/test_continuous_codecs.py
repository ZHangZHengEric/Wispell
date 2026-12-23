import torch
from wispell_video.continuous_codecs import (
    BalancedVisualCodec, ContinuousAudioCodec, pack_visual, unpack_visual)


@torch.no_grad()
def test_visual():
    m = BalancedVisualCodec()
    print("visual", sum(p.numel() for p in m.parameters()))
    x = torch.rand(3, 4, 3, 65, 47)
    z, _ = m.encode(x)
    assert z.shape == (3, 2, 5, 3, 32)
    y, _ = m.decode(z, (65, 47))
    es = ds = None
    for i in range(3):
        a, es = m.encode(x[i:i+1], es)
        b, ds = m.decode(a, (65, 47), ds)
        torch.testing.assert_close(a, z[i:i+1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(b, y[i:i+1], atol=1e-4, rtol=1e-4)
    z, _ = m.encode(x[:, :1])
    assert m.decode(z, (65, 47))[0].shape == x[:, :1].shape
    for t, h, w in [(1, 5, 3), (2, 18, 32), (2, 45, 80), (1, 64, 64)]:
        z = torch.randn(2, t, h, w, 32)
        packed = pack_visual(z)
        assert packed.shape[-1] == 4096
        assert torch.equal(z, unpack_visual(packed, t, h, w))


@torch.no_grad()
def test_audio():
    m = ContinuousAudioCodec()
    print("audio", sum(p.numel() for p in m.parameters()))
    x = torch.randn(2, 12000)
    z, _ = m.encode(x)
    assert z.shape == (2, 3, 32, 128)
    y, _ = m.decode(z)
    es = ds = None
    for i, block in enumerate(x.split(4000, -1)):
        a, es = m.encode(block, es)
        b, ds = m.decode(a, ds)
        torch.testing.assert_close(a, z[:, i:i+1], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(b, y[:, i*4000:(i+1)*4000], atol=1e-5, rtol=1e-4)
    m.stats.observe(z)
    torch.testing.assert_close(m.stats.restore(m.stats.normalize(z)), z)
