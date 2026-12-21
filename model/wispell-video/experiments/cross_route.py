"""Mixed sequences and paired AV overfit: route head gradients through the actual sequence graph."""

import torch


def route(net, hidden, full, audio, keep, audit=False):
    assert 0 <= keep <= 1
    params = (net.compress.weight, net.visual.analysis, net.sound.analysis.weight)
    # Preserve head-side codec gradients, including direct supervision.
    # Only the encoder contributions through the packed condition are routed.
    names = ("compress", "visual", "sound")
    if hasattr(net, "reader"):
        params += tuple(net.reader.parameters())
        names += tuple("reader." + name for name, _ in net.reader.named_parameters())
    if hasattr(net.fusion, "audio_features"):
        params += tuple(net.fusion.audio_features.parameters())
        names += tuple("wave_encoder." + name for name, _ in net.fusion.audio_features.named_parameters())
    if hasattr(net, "wave_encoder"):
        params += tuple(net.wave_encoder.parameters())
        names += tuple(
            "wave_encoder." + name for name, _ in net.wave_encoder.named_parameters()
        )
    before = [p.grad.clone() if p.grad is not None else 0 for p in params]

    def vjp(g):
        return torch.autograd.grad(
            hidden, params, grad_outputs=g, retain_graph=True, allow_unused=True
        )

    v, a = vjp(full - audio), vjp(audio)
    hidden.backward(full)
    stats = {}
    for i, (name, p) in enumerate(zip(names, params, strict=True)):
        is_sound = name == "sound" or name.startswith("wave_encoder.")
        own, foreign = (a[i], v[i]) if is_sound else (v[i], a[i])
        if own is None:
            assert foreign is None
            continue
        if audit:
            x, y = own.flatten(), foreign.flatten()
            xy = x @ y
            stats[name] = [
                float(t)
                for t in (
                    x.norm(),
                    y.norm(),
                    xy / (x.norm() * y.norm()).clamp_min(1e-30),
                    1 + keep * xy / (x @ x).clamp_min(1e-30),
                    (p.grad - before[i] - own - foreign).norm()
                    / (x.norm() + y.norm()).clamp_min(1e-30),
                )
            ]
        if keep != 1:
            p.grad.copy_(before[i] + own + keep * foreign)
    return stats
