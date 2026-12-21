"""Next-block training with isolated sequences and same-step reconstruction anchors."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from aligned_heads import configure
from audit_spatial_validation import SpatialModel, AutoConfig, register_moe, tr
from train_full_picture import history_memories

S = tr.SAMPLES


class NextBlock(nn.Module):
    """A separate causal sequence for each source span, right-padded only."""

    def __init__(self, trunk):
        super().__init__()
        self.body = trunk.body
        self.modality = trunk.modality
        self.register_buffer("input_rms", trunk.input_rms)
        self.project = nn.Linear(4096, 4096, bias=False)
        nn.init.normal_(self.project.weight, std=0.0005)

    def forward(self, sequences):
        tokens, tags = zip(*sequences)
        x = pad_sequence(tokens, batch_first=True).float()
        labels = pad_sequence(tags, batch_first=True)
        size = (x.square().mean(-1, keepdim=True) + 1e-8).sqrt()
        x = (x / size + self.modality(labels)) * self.input_rms
        y = self.body(inputs_embeds=x, use_cache=False).last_hidden_state
        out = self.project(nn.functional.rms_norm(y.float(), (4096,))).float() * size
        return [row[: len(tok)] for row, tok in zip(out, tokens, strict=True)]


def models(path, device="cuda"):
    register_moe()
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    cfg = state["config"]
    arm = cfg["manifests"][-1][1]
    if arm != "frame_refine" or cfg["trunk_parameters"]:
        raise ValueError("Expected no-trunk refinement checkpoint")
    torch.manual_seed(cfg["seed"])
    net = SpatialModel(AutoConfig.from_pretrained(".", local_files_only=True))
    predictor = NextBlock(net.trunk)
    configure(net, arm)
    if "wave_encoder.phase" in state["model"]:
        from refinement_heads import WaveHead

        net.wave_encoder = WaveHead()
    net.load_state_dict(state["model"])
    net.visual.train_one_jump = False
    net.visual.head.steps = 1
    net.requires_grad_(False)
    # The observed encoder and both codec paths remain fixed throughout AR.
    groups = {
        "projection": [
            net.fusion.expand if hasattr(net.fusion, "expand") else net.fusion.picture,
            net.visual.head.writer,
            net.visual.head.image_out,
            net.visual.head.expand,
        ],
        "dit": [net.visual.head.core],
        "wave": [net.wave_head],
    }
    net.to(device)
    heads = {}
    for name, modules in groups.items():
        heads[name] = [p for m in modules for p in m.requires_grad_(True).parameters()]
    return net, predictor.to(device), heads, state["step"]


def split_items(items, step):
    """Rotate intact spans. Keep anchor examples for every available modality."""
    anchors, forecast = [], []
    counts = {}
    for index, (kind, _, _, n, _, mask) in enumerate(items):
        if kind == "image" or n < 2:
            anchors.append(index)
            continue
        label = "av" if kind == "video" and mask.any() else kind
        counts[label] = counts.get(label, 0) + 1
        # Always include one reconstruction per represented stream.
        anchor = counts[label] == 1 or (counts[label] + step) % 3 == 0
        (anchors if anchor else forecast).append(index)
    return anchors, forecast


def prefix_inputs(kind, loaded):
    x, _, w, valid = loaded
    return kind, x[:-1] if x is not None else None, w[:, :-S], valid[:, :-S]


def decode_future(net, kind, previous, condition, previous_mask, seed, *, controls=None):
    """The caller never passes target pixels, waveform or next-token metadata."""
    if kind == "music":
        if controls is not None:
            controls["slots"] = net.sound.decode_blocks(net.audio_out(condition)[None])
        return None, None, net.reconstruct_music(None, block_condition=condition)[0]
    n = len(condition)
    assert n == len(previous)
    active = previous_mask.reshape(n, S).any(-1, keepdim=True)
    visual = torch.where(active, net.fusion.picture(condition), condition)
    codes = net.fusion.sound(condition)[None]
    slots = net.sound.decode_blocks(codes)
    audio = net.wave_head(slots)
    head = net.visual.head
    coarse, start = net.visual_history(previous, None)
    prev = net.visual.encode(previous)
    history = nn.functional.linear(coarse, net.visual.analysis.flatten(1)).flatten(-2)
    memory = history_memories(head.memory, history, prev, start)
    fields = (visual, condition, active) if hasattr(head, "av_writer") else (visual, condition)
    prepared = head.prepare(fields, [prev], memory=memory)
    if controls is not None:
        controls["slots"] = slots
        controls["projector"] = net.visual.decode(prepared[1], *previous.shape[2:4])
    noise = torch.randn(
        prev.shape,
        device=prev.device,
        generator=torch.Generator(device=prev.device).manual_seed(seed),
    )
    grid = net.visual.sample_grid(prepared, noise * net.visual.noise_std)
    return grid, net.visual.decode(grid, *previous.shape[2:4]), audio


def counts_for(items, indices, shifted):
    counts = [0] * 8
    for i in indices:
        kind, _, _, n, _, mask = items[i]
        counts[("image", "video", "music").index(kind)] += n - int(shifted)
        if mask is None:
            continue
        if shifted:
            known = mask[:, :-S].reshape(-1, S).any(-1, keepdim=True)
            mask = (mask[:, S:].reshape(-1, S) & known).reshape(1, -1)
        if mask.any():
            counts[3] += int(mask.sum())
            for j, width in enumerate(tr.WINDOWS):
                counts[4 + j] += int(tr.audio_windows(mask, width).sum())
    return counts


def forecast_loss(net, lp, kind, loaded, cond, counts, seed):
    x, _, w, valid = loaded
    previous = x[1:-1] if x is not None else None
    past_mask = valid[:, :-S]
    with torch.autocast("cuda", torch.bfloat16):
        grid, pred, audio = decode_future(net, kind, previous, cond, past_mask, seed)
        target = net.visual.encode(x[2:]) if x is not None else None
    picture = fm = sound = cond.new_zeros(())
    if pred is not None:
        gt = tr.rgb(x[2:])
        weight = len(cond) / counts[1]
        picture = tr.video_picture(pred.float(), gt, lp) * weight
        fm = (grid.float() - target.detach().float()).square().mean() * weight
    known = past_mask.reshape(-1, S).any(-1, keepdim=True)
    mask = (valid[:, S:].reshape(-1, S) & known).reshape(1, -1)
    if mask.any():
        sound = tr.audio_terms(audio.float(), w[:, S:], mask, counts)
    return torch.stack((fm, picture, sound))


def snapshot(heads):
    out = {}
    for name, params in heads.items():
        out[name] = [p.grad for p in params]
        for p in params:
            p.grad = None
    return out


def dot(a, b):
    return torch.stack(
        [torch.dot(x.flatten(), y.flatten()) for x, y in zip(a, b, strict=True)]
    ).sum()


@torch.no_grad()
def combine(heads, anchor, ratio=0.5):
    """Limit the forecast component in each group and remove conflicting directions."""
    stats = {}
    for name, params in heads.items():
        pairs = [
            (p, g) for p, g in zip(params, anchor[name], strict=True) if g is not None
        ]
        for p, g in zip(params, anchor[name], strict=True):
            if g is None:
                p.grad = None
        if not pairs:
            continue
        r = [g for _, g in pairs]
        f = [p.grad if p.grad is not None else torch.zeros_like(p) for p, _ in pairs]
        rr, ff, rf = dot(r, r), dot(f, f), dot(r, f)
        remove = (rf / rr.clamp_min(1e-24)).clamp_max(0)
        scale = (ratio * (rr / ff.clamp_min(1e-24)).sqrt()).clamp_max(1)
        for (p, g), h in zip(pairs, f, strict=True):
            p.grad = g + scale * (h - remove * g)
        stats[name + "/anchor_grad"] = rr.sqrt()
        stats[name + "/forecast_grad"] = ff.sqrt()
        stats[name + "/cosine"] = rf / (rr * ff).sqrt().clamp_min(1e-24)
    return stats


@torch.no_grad()
def guard_step(heads, anchor, before):
    """Protect first-order descent on anchors against Adam momentum, per parameter group."""
    stats = {}
    for name, params in heads.items():
        selected = [
            (p, g, b)
            for p, g, b in zip(params, anchor[name], before[name], strict=True)
            if g is not None
        ]
        if not selected:
            continue
        r = [g for _, g, _ in selected]
        update = [b - p for p, _, b in selected]
        norm = dot(r, r).sqrt()
        length = dot(update, update).sqrt()
        product = dot(update, r)
        adjust = (
            (0.01 * norm * length - product) / norm.square().clamp_min(1e-24)
        ).clamp_min(0)
        for p, g, _ in selected:
            p.sub_(adjust * g)
        actual = [b - p for p, _, b in selected]
        stats[name + "/descent_before"] = product
        stats[name + "/descent_after"] = dot(actual, r)
        stats[name + "/update"] = dot(actual, actual).sqrt()
    return stats


def data_settings():
    args = json.loads(Path("train_args.json").read_text())
    manifests = [(args[i - 1][2:], Path(args[i])) for i in (3, 5, 7, 9)]
    packs = tr.MediaPacks(manifests, 128, 4, 1981, 8)
    packs.shuffle_sources_after = 0
    return args, packs
