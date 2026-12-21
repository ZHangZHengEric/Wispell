"""Run one paired arm using the mixed trainer and a config-only Micro."""
import hashlib
import json
from pathlib import Path
import torch
from aligned_heads import SPATIAL_ARMS, configure
from transformers import AutoConfig
import train_mixed_reconstruction as tr
import micro_media as micro
from wispell.moe import register_moe
from head_factorial_models import planes


class SpatialEndpoint(micro.MeasuredField):
    """Spatially conditioned endpoint. Each experimental arm chooses its readout."""

    def sample_endpoint_flow(self, prepared, noise):
        if not getattr(self, "use_feedback", False) or getattr(
            self, "ablation", None
        ) in ("no_feedback", "no_state"):
            return super().sample_endpoint_flow(prepared, noise)
        from refinement_heads import feedback_prefix

        self.eval_base = prepared[1].detach()
        return feedback_prefix(self, prepared, noise, self.steps, self.steps)[0]

    def prepare_image(self, hidden, height, width, reference_grids=()):
        if getattr(self, "learned_image", False):
            ctx = self.core.prepare_image(hidden, height, width, reference_grids)
            return ctx, self.image_out(hidden, height, width)
        if not getattr(self, "pair_image", False):
            return super().prepare_image(hidden, height, width, reference_grids)
        from sparse_heads import decode_pairs

        if getattr(self, "rank_image", False):
            from rank_condition import receive

            cells = receive(hidden, height, width)
        else:
            cells = decode_pairs(hidden, height, width)
        layout = torch.nn.functional.linear(cells, self.image_out.weight.T)
        ctx = self.core.prepare_image(hidden, height, width, reference_grids)
        if getattr(self, "use_evidence", False):
            ctx = (ctx[0], None, cells, ctx[-1])
        return ctx, layout.float()

    def endpoint_loss(self, prepared, noise, uniform_time, target, counts, one_jump):
        if getattr(self, "rollout_training", False):
            from refinement_heads import rollout_loss

            return rollout_loss(self, prepared, noise, uniform_time, target, counts)
        error, clean = super().endpoint_loss(
            prepared, noise, uniform_time, target, counts, one_jump
        )
        if getattr(self, "velocity_objective", False):
            if one_jump:
                raise ValueError("Velocity weighting requires straight interpolants")
            # The model still predicts the clean grid. Match velocity error
            # along the same straight interpolant, limiting late-time leverage.
            t = ((uniform_time - 0.25) / 0.75).clamp_min(0)
            weight = 4.0 / (1 - t.float()).clamp_min(0.125).square()
            error = error * weight[:, None, None, None]
        return error, clean

    def prepare(self, hidden, history, *, memory=None):
        if not getattr(self, "full_condition", False):
            return super().prepare(hidden, history, memory=memory)
        if hasattr(self, "av_writer"):
            from dense_av import layout as dense_layout

            layout, raw, present = hidden
            prev = history[-1][..., -256:].float()
            return self.core.prepare(raw, history, memory=memory), dense_layout(
                self, layout, prev, present
            )
        layout, raw = hidden
        prev = history[-1][..., -256:].float()
        if hasattr(self, "shift_basis"):
            from motion_condition import layout as motion_layout

            ctx = self.core.prepare(raw, history, memory=memory)
            if getattr(self, "use_evidence", False):
                spatial, cells = motion_layout(self, layout, prev, return_cells=True)
                return (ctx[0], ctx[1], cells, ctx[-1]), spatial
            return ctx, motion_layout(self, layout, prev)
        spatial = self.expand(self.writer(layout, *prev.shape[1:3])).float()
        return self.core.prepare(raw, history, memory=memory), spatial + prev.repeat(1, 1, 1, 4)

    def endpoint(self, prepared, state, t):
        ctx, spatial = prepared
        if getattr(self, "full_condition", False):
            return self.core(ctx, spatial, state, t)
        patch = self.core.patch
        layout = ctx[1] + torch.nn.functional.conv2d(
            planes(spatial), patch.weight, stride=patch.stride
        )
        raw = self.core(
            (ctx[0], layout, *ctx[2:]), state, t, torch.zeros_like(state)
        ).float()
        if hasattr(self, "local_endpoint"):
            return self.local_endpoint(spatial, raw)
        return raw


class GainField(micro.MeasuredField):
    def endpoint(self, prepared, state, t):
        ctx, base = prepared
        raw = self.core(ctx, state, t, torch.zeros_like(state)).float()
        return base.float() + self.gain * raw


class VelocityField(micro.MeasuredField):
    def prepare(self, hidden, history, *, memory=None):
        return self.core.prepare(hidden, history, memory=memory), None

    def prepare_image(self, hidden, height, width, reference_grids=()):
        return self.core.prepare_image(hidden, height, width, reference_grids), None

    def forward(self, prepared, state, t, noise=None):
        return self.core(prepared[0], state, t, torch.zeros_like(state)).float()

    def sample_endpoint_flow(self, prepared, noise):
        x = noise.float()
        for j in range(self.steps):
            x = (
                x
                + self(prepared, x, x.new_full((len(x),), j / self.steps)) / self.steps
            )
        return x

    def endpoint_loss(self, prepared, noise, uniform_time, target, counts, one_jump):
        if one_jump:
            raise ValueError("Direct velocity uses straight interpolants")
        t = ((uniform_time - 0.25) / 0.75).clamp_min(0)
        counts[0].add_((t == 0).sum())
        counts[1].add_(t.numel())
        u = t[:, None, None, None]
        start, goal = noise.float(), target.detach().float()
        x = torch.lerp(start, goal, u)
        v = self(prepared, x, t)
        return (v - (goal - start)).square(), x + (1 - u) * v


def main(arm, config, argv, *, stream=False, full=False):
    if arm not in (*"ABCDE", *SPATIAL_ARMS):
        raise ValueError("unknown head configuration")
    if full:
        stream = True
    if stream and not full and "--stop-after" not in argv:
        raise ValueError(
            "Short streaming comparison requires --stop-after. Use --full for checkpoints."
        )
    register_moe()
    cfg = AutoConfig.from_pretrained(config, local_files_only=True)
    direct = arm == "E"
    spatial = arm in SPATIAL_ARMS
    additive = not (direct or spatial)

    class Trial(micro.MicroMedia):
        field_type = SpatialEndpoint if spatial else VelocityField if direct else GainField

        def __init__(self, path):
            super().__init__(cfg)
            digest = hashlib.sha256()
            for k, v in self.state_dict().items():
                digest.update(k.encode())
                digest.update(v.contiguous().numpy().tobytes())
            print("initial_model", digest.hexdigest(), flush=True)
            if spatial and arm != "spatial":
                configure(self, arm)
            if additive:
                self.visual.head.gain = (
                    torch.nn.Parameter(torch.tensor(0.05))
                    if arm == "D"
                    else dict(A=0.05, B=0.2, C=1.0)[arm]
                )

    class FixedPack(tr.MediaPacks):
        def __init__(self, *args):
            super().__init__(*args)
            self.grouped = {k: {"train": v["train"]} for k, v in self.grouped.items()}
            if not stream:
                assert self.total == self.length == 16
            self.digests.append(
                (
                    "trial",
                    arm,
                    hashlib.sha256(
                        Path(config, "config.json").read_bytes()
                    ).hexdigest(),
                )
            )

        def pack(self, index):
            return super().pack(index) if stream else self.chunks

    original_load = tr.load_cpu_pack
    batch = []

    def cached(packs, index, edge, readers):
        if not batch:
            batch.append(original_load(packs, 0, edge, readers))
            assert batch[0][1][:3] == [4, 8, 4] and batch[0][1][7] == 4, batch[0][1]
        return batch[0]

    @torch.inference_mode()
    def score(net, packs, a, device):
        net.eval()
        out, totals = {}, {}
        for i in range(4 if stream else 1):
            items, _, inputs = (original_load if stream else cached)(
                packs, i, a.edge, None
            )
            measure(net, items, inputs, a, device, totals, i)
        for k, (e, p) in totals.items():
            out["fixed_train/" + k] = 10 * tr.math.log10(max(p, 1e-20) / max(e, 1e-20))
        if additive:
            out["fixed_train/gain"] = float(net.visual.head.gain)
            for kind in ("image", "video"):
                prefix = "fixed_train/" + kind + "/"
                out[prefix + "gain_db"] = (
                    out[prefix + "dit_psnr"] - out[prefix + "base_psnr"]
                )
        net.train()
        return out

    def measure(net, items, inputs, a, device, totals, i):
        loaded = tr.stage_inputs(inputs, device)
        with torch.autocast("cuda", torch.bfloat16):
            codes, tags = zip(
                *(
                    net.observed(item[0], x, w, m)
                    for item, (x, _, w, m) in zip(items, loaded)
                )
            )
            h = net.trunk(torch.cat(codes), torch.cat(tags))

        def add(k, err, power):
            e, p = totals.get(k, (0, 0))
            totals[k] = (e + float(err), p + float(power))

        offset = 0
        for (kind, _, _, n, *_), (x, refs, w, m) in zip(items, loaded):
            block = h[offset : offset + n]
            seed = a.seed + 1000000 + offset + i * a.length
            offset += n
            snd = None
            with torch.autocast("cuda", torch.bfloat16):
                if kind == "music":
                    snd, _ = net.reconstruct_music(w, block_condition=block)
                elif kind == "image":
                    rec, pred = net.reconstruct_image(
                        x,
                        block_condition=block,
                        sample=True,
                        references=refs,
                        generator=torch.Generator(device=device).manual_seed(seed),
                    )
                    gt = tr.rgb(x[:, None])
                else:
                    rec, pred, snd = net(
                        x, w, m, seed, sample=True, block_condition=block
                    )
                    gt = tr.rgb(x[1:])
                if kind != "music" and additive:
                    base = net.visual.decode(net.visual.head.eval_base, *gt.shape[-2:])
                    net.visual.head.eval_base = None
            if snd is not None:
                add(
                    kind + "/snr",
                    (snd.float() - w)[m].square().sum(),
                    w[m].square().sum(),
                )
            if kind == "music":
                continue
            for key, y in [("codec", rec), ("dit", pred)] + (
                [("base", base)] if additive else []
            ):
                err = (y.float().clamp(0, 1) - gt).square()
                add(kind + "/" + key + "_psnr", err.sum(), gt.numel())
                if kind == "video":
                    label = "av" if m.any() else "silent"
                    add(label + "/" + key + "_psnr", err.sum(), gt.numel())

    micro.MicroMedia = Trial
    tr.MediaPacks = FixedPack
    if not stream:
        tr.load_cpu_pack = cached
    tr.score = score
    original_save = tr.atomic_save

    def save(state, path):
        if full or (not stream and state["step"] % 512 == 0):
            original_save(state, path)

    tr.atomic_save = save
    if "--offline" not in argv:
        import swanlab

        init = swanlab.init

        def named(**kw):
            kw["experiment_name"] = "omni-gain-" + arm + "-" + Path.cwd().name
            kw["config"] = {
                **kw["config"],
                "manifests": [v[2] for v in kw["config"]["manifests"]],
                "arm": arm,
                "micro_source": "random",
                "objective": "spatial_endpoint" if spatial else "direct_velocity" if direct else "endpoint",
            }
            return init(**kw)

        swanlab.init = named
    tr.cli(
        argv
        + [
            "--micro-checkpoint",
            str(config),
            "--one-jump" if additive else "--no-one-jump",
        ]
    )


if __name__ == "__main__":
    import sys

    full = "--full" in sys.argv
    if full:
        sys.argv.remove("--full")
    stream = "--stream" in sys.argv
    if stream:
        sys.argv.remove("--stream")
    main(
        sys.argv[1],
        Path.cwd(),
        json.loads(Path("train_args.json").read_text()) + sys.argv[2:],
        stream=stream,
        full=full,
    )
