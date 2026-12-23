import torch
from wispell_video.causal_audio import CausalAudioTokenizer, MusicMarkers


def test_stream():
    torch.manual_seed(88)
    m = CausalAudioTokenizer(128)
    z = torch.randn(2, 5, 32, 128)
    eps = torch.randn_like(z)
    seg = torch.tensor([[1, 1, 1, 2, 2], [1, 2, 2, 2, 3]])
    k = torch.full_like(seg, 8)
    t = torch.zeros_like(seg, dtype=torch.float)
    ids, q = m.quantize(z, seg)
    memory = m.memory(z, q, k)
    v = m.velocity(eps, t, q, k, memory, seg)
    for i in range(5):
        y, _ = m.decode_block(
            ids[:, i, :8], eps[:, i], 1, memory[:, :i], seg[:, : i + 1]
        )
        torch.testing.assert_close(y, eps[:, i] + v[:, i], atol=3e-6, rtol=1e-5)
    other = z.clone()
    other[:, :3] += 2.0
    other[:, 4:] -= 1.0
    assert torch.equal(m.encode(other, 8, seg)[0, 3], ids[0, 3, :8])
    clean = memory.clone()
    clean[:, 2:] += 3
    torch.testing.assert_close(m.velocity(eps, t, q, k, clean, seg)[:, :3], v[:, :3])
    diff = m.decode(ids[:, :, :8], 2, eps, seg)
    independent = m.decode(ids[:1, 3:, :8], 2, eps[:1, 3:])
    torch.testing.assert_close(diff[:1, 3:], independent, atol=4e-6, rtol=1e-5)
    m(z, k, t, eps, seg)[0].mean().backward()
    for read in (m.enc_read, m.dec_read):
        assert read.kv.weight.grad.norm() > 0


def test_markers(tmp_path):
    (tmp_path / "added_tokens.json").write_text(
        '{"<|music_start|>": 10000,"<|music_frame|>":10001,"<|music_end|>":10002}'
    )
    control = MusicMarkers(tmp_path)
    assert control.segments(control.pack(torch.tensor([[0, 0, 1, 0]]))).tolist() == [
        [1, 1, 2, 2]
    ]


def test_control_reset(tmp_path):
    from wispell_video.audio_stream import AudioStream
    from wispell_video.continuous_codecs import ContinuousAudioCodec

    test_markers(tmp_path)
    torch.manual_seed(47)
    m = CausalAudioTokenizer(128).eval()
    c = ContinuousAudioCodec().eval()
    markers = MusicMarkers(tmp_path)
    stream = AudioStream(m, c, markers)
    x = torch.randn(1, 12000)
    noise = torch.randn(1, 3, 32, 128)
    ids = m.encode(c.stats.normalize(c.encode(x)[0]), 8)
    expected = c.decode(c.stats.restore(m.decode(ids, 2, noise)))[0]
    for _ in range(2):
        stream.control(markers.start)
        for i, piece in enumerate(x.split(4000, 1)):
            prefix = stream.encode(markers.frame, piece, 8)
            assert torch.equal(prefix, ids[:, i])
            wav = stream.decode(markers.frame, prefix, 2, noise[:, i])
            torch.testing.assert_close(
                wav, expected[:, 4000 * i : 4000 * (i + 1)], atol=1e-5, rtol=1e-4
            )
        stream.control(markers.end)
        assert stream.decoder_history is None and stream.encoder_state is None
