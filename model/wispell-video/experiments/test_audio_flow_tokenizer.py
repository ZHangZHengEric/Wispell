import torch

from wispell_video.audio_tokenizer import AudioFlowTokenizer, FSQ


def test_shared_alphabet():
    q = FSQ()
    ids = torch.arange(8192)
    values = q.unpack(ids)
    assert values.unique(dim=0).shape[0] == 8192
    recovered, _ = q(torch.atanh(values.clamp(-0.999, 0.999)))
    assert torch.equal(ids, recovered)


def test_prefix_flow():
    torch.manual_seed(41)
    model = AudioFlowTokenizer()
    z = torch.randn(2, 32, 128)
    eps = torch.randn_like(z)
    t = torch.rand(2)
    keep = torch.tensor([4, 4])
    ids, q = model.encoder(z)
    assert torch.equal(ids[:, :4], model.encode(z, 4))
    with torch.no_grad():
        v = model.flow(eps, t, q, keep)
        q2 = q.clone()
        q2[:, 4:] = torch.randn_like(q2[:, 4:])
        torch.testing.assert_close(v, model.flow(eps, t, q2, keep))
        pred = model.decode(ids[:, :4], steps=1, noise=eps)
        torch.testing.assert_close(pred, eps + model.flow(eps, torch.zeros(2), q, keep))
    loss, _ = model(z, keep, t, eps)
    loss.mean().backward()
    assert model.encoder.inp.weight.grad.norm() > 0
    assert model.flow.velocity.weight.grad.norm() > 0
