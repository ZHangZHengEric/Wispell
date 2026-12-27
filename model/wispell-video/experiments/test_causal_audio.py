import torch
from wispell_video.causal_audio import CausalAudioTokenizer, MusicMarkers


def test_residual64():
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True)
    z = torch.randn(1, 4, 32, 128)
    seg = torch.tensor([[0, 0, 1, 1]])
    keep = torch.tensor([[1, 32, 33, 64]])
    eps = torch.randn_like(z)
    ids = m.encode(z, segments=seg)
    assert ids.shape == (1, 4, 64)
    for steps in (0, 2):
        full = m.decode(ids, steps, eps, seg)
        reset = m.decode(ids[:, 2:], steps, eps[:, 2:])
        torch.testing.assert_close(full[:, 2:], reset, atol=1e-5, rtol=1e-4)
    for det in (False, True):
        m.zero_grad(set_to_none=True)
        mask = torch.full_like(seg, det, dtype=torch.bool)
        err, _, pred = m(z, keep, torch.rand(1, 4), eps, seg, mask, endpoint=True)
        (err.mean() + pred.square().mean()).backward()
        assert m.encoder.out[1].weight.grad.norm() > 0
        assert bool(m.direct.velocity.weight.grad.norm() > 0) == det
        assert bool(m.flow.velocity.weight.grad.norm() > 0) != det


def test_dual_history_sparse_queries_and_gradients():
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True)
    z = torch.randn(2, 8, 32, 128)
    seg = torch.tensor([[0]*5 + [1]*3, [1]*8])
    k = torch.full_like(seg, 64)
    t, eps = torch.rand(2, 8), torch.randn_like(z)
    pos = torch.tensor([[4, 6], [2, 7]])
    ix = torch.arange(2)[:, None], pos
    with torch.no_grad():
        _, q = m.quantize(z, seg)
        mem = m.memory(z, q, k)
        full = m.velocity(z, t, q, k, mem, seg)
        sparse = m.velocity(z[ix], t[ix], q[ix], k[ix], mem, seg, positions=pos)
        torch.testing.assert_close(full[ix], sparse, atol=1e-5, rtol=1e-4)
    for det in (False, True):
        m.zero_grad(set_to_none=True)
        _, direct, flow = m(z, k, t, eps, seg, flow_indices=(pos, pos - 1))
        if det:
            loss = sum((y-z).square().mean() for y in direct)
        else:
            loss = sum(err.mean() + y.square().mean() for err, y in flow)
        loss.backward()
        for module in (m.encoder, m.enc_read, m.direct, m.direct_read):
            assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()) == det
        for module in (m.flow, m.dec_read, m.base_condition):
            assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()) != det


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


def test_large120_isolated_flow():
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True,
                             large120=True, isolate_flow=True)
    assert len(m.encoder.blocks) == 6 and m.encoder.inp.out_features == 512
    assert len(m.direct.blocks) - 1 == 7 and m.direct.code.out_features == 512
    assert len(m.flow.blocks) - 1 == 11 and m.flow.code.out_features == 768
    z = torch.randn(1, 4, 32, 128)
    seg = torch.tensor([[0, 0, 1, 1]])
    keep = torch.tensor([[1, 4, 16, 64]])
    eps = torch.randn_like(z)
    for direct in (False, True):
        m.zero_grad(set_to_none=True)
        mask = torch.full_like(seg, direct, dtype=torch.bool)
        err, ids, pred = m(z, keep, torch.rand(1, 4), eps, seg, mask, endpoint=True)
        (err.mean() + pred.square().mean()).backward()
        for group, expected in (([m.encoder, m.enc_read, m.direct, m.direct_read], direct),
                                ([m.flow, m.dec_read, m.base_condition], not direct)):
            for module in group:
                assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()) == expected
    torch.testing.assert_close(m.decode(ids, 2, eps, seg)[:, 2:],
                               m.decode(ids[:, 2:], 2, eps[:, 2:]), atol=2e-5, rtol=1e-4)


def test_audio_chart_groups():
    from audio_dual_history import accumulate_observed, by_prefix
    from audio_dual_charts import History, Lines
    import json

    totals = torch.zeros(2, 2, 64, 3)
    seg = torch.tensor([[1, 1, 2, 2, 2]])
    valid = torch.tensor([[True, True, True, True, False]])
    keep = torch.tensor([[1, 4, 8, 64, 64]])
    direct = torch.tensor([[True, False, False, True, True]])
    err = torch.tensor([[1., 2., 3., 4., 100.]], requires_grad=True)
    for delta in (0, 2):
        accumulate_observed(totals, keep, valid, seg, direct, err+delta, err*2)
    assert not totals.requires_grad and totals[..., 0].sum() == 8
    data = by_prefix(totals)
    assert data['local_det_mse'][0] == 2 and data['local_det_mse'][1] is None
    assert data['context_flow_mse'][3] == 3 and data['local_flow_mel'][7] == 6
    assert data['context_det_mse'][63] == 5
    h = History()
    h.update({'prefix': data}, 101)
    assert len(h.charts) == 8
    chart = json.loads(Lines(h.charts['loss/context_det_mse']).dump_options())
    assert [s['name'] for s in chart['series']] == '1 2 4 8 16 32 64'.split()
    assert chart['series'][-1]['data'] == [[101, 5]]


def test_swanlab_direction_labels():
    from audio_dual_charts import metric_label

    assert metric_label("panel_snr/flow8").endswith("↑ dB")
    assert metric_label("loss/context_det_mse").endswith("↓")
    assert metric_label("flow/gain_8_vs_4").endswith("↑ (>0)")
    assert metric_label("flow/win_8_vs_1").endswith("↑ (>0.5)")
    assert metric_label("flow/target_drift").endswith("↓ 更稳定")
    assert metric_label("flow/seed_sensitivity").endswith("[观察]")
    assert metric_label("train/lr").endswith("[观察]")


@torch.no_grad()
def test_history_window():
    torch.manual_seed(72)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True, history_blocks=16)
    assert m.length == 128
    seg = torch.zeros(1, 18, dtype=torch.long)
    for read in (m.enc_read, m.direct_read, m.dec_read):
        x = torch.randn(1, 18, 3, read.q[1].in_features)
        mem = torch.randn(1, 18, 3, read.kv.in_features)
        y = read(x, mem, seg)
        mem[:, 0] += 10
        changed = read(x, mem, seg)
        torch.testing.assert_close(changed[:, 17], y[:, 17])
        assert not torch.allclose(changed[:, 16], y[:, 16])
        reset = seg.clone()
        reset[:, -1] = 1
        torch.testing.assert_close(read(x, mem, reset)[:, -1], x[:, -1])
    ids = torch.randint(8192, (1, 18, 64))
    noise = torch.randn(1, 18, 32, 128)
    history = None
    for i in range(18):
        _, history = m.decode_block(ids[:, i], noise[:, i], 1, history)
        assert history.shape[1] == min(i + 1, 16)


def test_decoder_only_mel(decoder_only=True):
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=64, residual=True,
                             isolate_flow=True, history_blocks=16)
    z = torch.randn(1, 4, 32, 128)
    seg = torch.zeros(1, 4, dtype=torch.long)
    det = torch.tensor([[True, False, True, False]])
    args = (z, torch.tensor([[1, 4, 16, 64]]), torch.rand(1, 4), torch.randn_like(z), seg, det)
    err, _, y = m(*args, endpoint=True, decoder_only_mel=decoder_only)
    with torch.no_grad():
        old, _, old_y = m(*args, endpoint=True)
        torch.testing.assert_close(y, old_y)
        torch.testing.assert_close(err, old)
    from train_audio_flow import ContinuousAudioCodec, MultiMel
    codec = ContinuousAudioCodec().requires_grad_(False).eval()
    wave = codec.decode(y.reshape(-1, 1, 32, 128))[0].reshape(-1, 4000)
    mel = MultiMel()(wave, torch.randn_like(wave)).reshape_as(err)
    for loss, expected in [(err[det].mean(), (True, True, False)),
                           (mel[det].mean(), (not decoder_only, True, False)),
                           (err[~det].mean(), (False, False, True)),
                           (mel[~det].mean(), (False, False, True))]:
        m.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        for parts, want in zip(((m.encoder, m.enc_read), (m.direct, m.direct_read),
                                (m.flow, m.dec_read, m.base_condition)), expected):
            assert any(p.grad is not None and p.grad.abs().max() > 0
                       for part in parts for p in part.parameters()) == want


def test_flow_qk_norm():
    from audio_flow_diagnostics import attention_stats
    from train_audio_flow import residual_groups
    from wispell_video.audio_tokenizer import normalize_qk

    torch.manual_seed(41)
    kwargs = dict(length=128, mode_marker=True, slots=64, residual=True,
                  isolate_flow=True, history_blocks=16, flow_shape=(128, 3))
    old = CausalAudioTokenizer(**kwargs)
    new = CausalAudioTokenizer(**kwargs, flow_qk_norm=True)
    new.load_state_dict(old.state_dict(), strict=True)
    assert new.dec_read.qk_norm and not new.enc_read.qk_norm and not new.direct_read.qk_norm
    assert all(b.qk_norm for b in new.flow.blocks[:-1])
    assert not any(b.qk_norm for b in new.direct.blocks[:-1])
    packed = torch.randn(2, 96, 3 * 128) * 1e4
    assert attention_stats(new.flow.blocks[0], packed)[2] <= 8.001
    q, k = normalize_qk(packed.bfloat16(), torch.zeros_like(packed).bfloat16())
    assert q.dtype == k.dtype == torch.bfloat16 and not k.any()
    seg = torch.tensor([[0, 0, 1, 1]])
    z = torch.randn(1, 4, 32, 128)
    eps = torch.randn_like(z)
    ids = old.encode(z, segments=seg)
    assert torch.equal(ids, new.encode(z, segments=seg))
    torch.testing.assert_close(old.decode(ids, 0, eps, seg), new.decode(ids, 0, eps, seg))
    y = new.decode(ids, 2, eps, seg)
    torch.testing.assert_close(y[:, 2:], new.decode(ids[:, 2:], 2, eps[:, 2:]), atol=2e-5, rtol=1e-4)
    assert not torch.allclose(y, old.decode(ids, 2, eps, seg))
    groups = residual_groups(new)
    assert sum(map(len, groups)) == len(list(new.parameters()))
    mask = torch.zeros_like(seg, dtype=torch.bool)
    err, _ = new(z, torch.full_like(seg, 64), torch.rand_like(seg.float()), eps, seg, mask)
    err.mean().backward()
    assert all(p.grad is None or not p.grad.any() for p in groups[0] + groups[1])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in groups[2])
    assert new.flow.blocks[0].qkv.weight.grad.norm() > 0


def test_time_block_zero_and_condition():
    from wispell_video.causal_audio import TimeBlock
    torch.manual_seed(71)
    block = TimeBlock(128, True)
    x = torch.randn(2, 5, 128)
    t = torch.randn(2, 128)
    mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
    mask[..., 2] = False
    y = block(x, mask, t)
    torch.testing.assert_close(x, y, rtol=0., atol=0.)
    y.square().mean().backward()
    assert block.mod[-1].weight.grad.norm() > 0
    with torch.no_grad():
        block.mod[-1].weight.add_(block.mod[-1].weight.grad, alpha=-0.1)
        assert not torch.equal(block(x, mask, t), block(x, mask, -t))
        changed = x.clone()
        changed[:, 2] = torch.randn_like(x[:, 2])
        torch.testing.assert_close(block(x, mask, t)[:, 3:], block(changed, mask, t)[:, 3:])


def test_two_step_endpoint():
    _check_two_step_endpoint(False)


def test_full_latent_two_step_endpoint():
    _check_two_step_endpoint(True)


def test_f2_two_step_endpoint():
    _check_two_step_endpoint(True, direct_tokens=True)


def _check_two_step_endpoint(full_latent, direct_tokens=False):
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=128, residual=True,
                             isolate_flow=True, flow_shape=(128, 3),
                             history_blocks=16, flow_qk_norm=True, flow_adaln=True,
                             full_latent_flow=full_latent, direct_tokens=direct_tokens)
    for module in (m.encoder, m.enc_read, m.direct, m.direct_read):
        module.requires_grad_(False)
    z = torch.randn(1, 3, 32, 128)
    seg = torch.tensor([[0, 0, 1]])
    keep = torch.full_like(seg, 32)
    noise = torch.randn_like(z)
    outputs = []

    def capture(module, args, output):
        output.retain_grad()
        outputs.append(output)

    inputs = []
    if direct_tokens:
        m.flow.blocks[0].register_forward_pre_hook(
            lambda _, args: inputs.append((args[0].detach(), args[2].detach())))
    if direct_tokens:
        # AdaLN-Zero starts with identity blocks. Only after an optimizer step
        # can the state positions attend to the separate Direct positions.
        opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=5e-6)
        warm = m(z, keep, None, noise, seg, endpoint=True, rollout_two=True)[0]
        warm.mean().backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
        assert m.base_condition.weight.grad.norm() == 0
        assert m.flow.blocks[0].mod[-1].weight.grad.norm() > 0
        opt.step()
        opt.zero_grad(set_to_none=True)
        inputs.clear()
    handle = m.flow.velocity.register_forward_hook(capture)
    err, ids, pred = m(z, keep, None, noise, seg, endpoint=True, rollout_two=True)
    handle.remove()
    torch.testing.assert_close(err, (pred - z).square().mean((-1, -2)))
    err.mean().backward()
    assert len(outputs) == 2 and all(x.grad.norm() > 0 for x in outputs)
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    assert m.base_condition.weight.grad.norm() > 0
    with torch.no_grad():
        # The same two velocities must be integrated in both modes.
        integrated = noise + 0.5 * outputs[0].reshape_as(noise) + 0.5 * outputs[1].reshape_as(noise)
        if not full_latent:
            q = m.encoder.fsq.unpack(ids)
            integrated += m.sample_latent(noise, q, keep, m.memory(z, q, keep), seg, ids, 0)
        torch.testing.assert_close(pred, integrated)
    if direct_tokens:
        assert len(inputs) == 2
        first, second = [h - time[:, None] for h, time in inputs]
        assert first.shape == second.shape == (3, 64, 128)
        torch.testing.assert_close(first[:, :32], second[:, :32])
        assert not torch.allclose(first[:, 32:], second[:, 32:])
        assert m.flow.token_type.grad.norm() > 0
        assert m.dec_read.kv.weight.grad.norm() > 0
    # First blocks after resets have identical history in training and streaming.
    with torch.no_grad():
        stream = m.decode(ids[..., :32], 2, noise, seg)
        torch.testing.assert_close(pred[:, ::2], stream[:, ::2], atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_f2_past_only():
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=128, residual=True,
                             isolate_flow=True, flow_shape=(128, 3), history_blocks=16,
                             flow_qk_norm=True, flow_adaln=True, full_latent_flow=True,
                             direct_tokens=True)
    seg = torch.zeros(1, 18, dtype=torch.long)
    x = torch.randn(1, 18, 32, 128)
    d = torch.randn_like(x)
    mem = torch.randn(1, 18, 32, m.memory_dim)

    def run():
        # No discrete tokens or keep mask required once Direct has run.
        return m.velocity(x, seg.float(), None, None, mem, seg, base=d)

    y = run()
    mem[:, 0] += 2
    changed = run()
    torch.testing.assert_close(y[:, [0, 17]], changed[:, [0, 17]])
    assert not torch.allclose(y[:, 16], changed[:, 16])
    mem[:, -1] += 3
    torch.testing.assert_close(run(), changed)
    seg[:, -1] = 1
    reset = run()
    mem[:, :-1] += 1
    torch.testing.assert_close(run()[:, -1], reset[:, -1])


def test_f3_continuous_velocity():
    torch.manual_seed(41)
    m = CausalAudioTokenizer(128, mode_marker=True, slots=128, residual=True,
                             isolate_flow=True, flow_shape=(128, 3), history_blocks=16,
                             flow_qk_norm=True, flow_adaln=True, full_latent_flow=True,
                             direct_tokens=True)
    for module in (m.encoder, m.enc_read, m.direct, m.direct_read):
        module.requires_grad_(False)
    z = torch.randn(1, 3, 32, 128)
    eps = torch.randn_like(z)
    seg = torch.tensor([[0, 0, 1]])
    keep = torch.tensor([[16, 32, 128]])
    t = torch.tensor([[0., .37, .96]])
    states, velocities = [], []
    m.flow.noisy.register_forward_pre_hook(lambda _, args: states.append(args[0]))
    m.flow.velocity.register_forward_hook(lambda _, args, y: velocities.append(y))
    err, ids, pred = m(z, keep, t, eps, seg, endpoint=True)
    assert len(states) == len(velocities) == 1
    state = eps.lerp(z, t[..., None, None])
    torch.testing.assert_close(states[0], state.flatten(0, 1))
    v = velocities[0].reshape_as(z)
    torch.testing.assert_close(err, (v - (z - eps)).square().mean((-1, -2)))
    torch.testing.assert_close(pred, state + (1 - t[..., None, None]) * v)
    err.mean().backward()
    assert all((p.grad is not None) == p.requires_grad for p in m.parameters())
    assert m.dec_read.kv.weight.grad.norm() > 0
    with torch.no_grad():
        # At t=0, the first block's estimate must equal a one-step decode.
        stream = m.decode(ids[:, :1, :16], 1, eps[:, :1], seg[:, :1])
        torch.testing.assert_close(pred[:, :1], stream, atol=1e-5, rtol=1e-4)


def test_flow_time_samplers():
    from train_audio_flow import sample_flow_time

    for mode in ("uniform", "logit-normal"):
        torch.manual_seed(41)
        t = sample_flow_time((4, 128), "cpu", mode)
        torch.manual_seed(41)
        ref = torch.rand(4, 128) if mode == "uniform" else torch.sigmoid(torch.randn(4, 128) + .4)
        torch.testing.assert_close(t, ref, atol=0, rtol=0)
