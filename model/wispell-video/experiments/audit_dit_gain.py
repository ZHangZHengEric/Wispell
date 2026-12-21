"""Compare the two visual gradient paths on identical fixed mixed packs."""
import json
import sys
from pathlib import Path

import torch
from compare_dit_gain import GainField, micro, tr, register_moe, AutoConfig


class AuditField(GainField):
    def endpoint(self, prepared, state, t):
        if torch.is_grad_enabled():
            self.base = prepared[1]
        return super().endpoint(prepared, state, t)


class AuditModel(micro.MicroMedia):
    field_type = AuditField


def audit(net, path, items, counts, inputs, metric):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    arm = path.parent.name
    assert ck["config"]["manifests"][-1][1] == arm
    head = net.visual.head
    gains = dict(A=0.05, B=0.2, C=1.0)
    if arm == "D":
        head.gain = float(ck["model"].pop("visual.head.gain"))
    else:
        head.gain = gains[arm]
    net.load_state_dict(ck["model"])
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        codes, tags = zip(
            *(
                net.observed(item[0], x, w, m)
                for item, (x, _, w, m) in zip(items, inputs)
            )
        )
        hidden = net.trunk(torch.cat(codes), torch.cat(tags))
    data = {}
    for j in range(8):
        offset = 0
        for item, loaded in zip(items, inputs):
            kind, _, _, n, _, mask = item
            h = hidden[offset : offset + n].detach().requires_grad_()
            seed = 1981 + 2000000 + 16 * j + offset
            offset += n
            if kind == "music":
                continue
            values = tr.span_losses(
                net, metric, item, [], counts, 1, 192, "cuda", seed, loaded, h
            )
            total, local = torch.autograd.grad(
                values[:2].sum(), (h, head.base), retain_graph=True
            )
            base = torch.autograd.grad(head.base, h, local)[0].float()
            dit = total.float() - base
            key = kind if kind == "image" else "av" if mask.any() else "silent"
            vals = data.setdefault(key, [])
            vals.append(
                torch.stack(
                    [base.square().sum(-1), dit.square().sum(-1), (base * dit).sum(-1)],
                    -1,
                )
            )
    for key, vals in data.items():
        m = torch.cat(vals).double()
        b, d, dot = m.sum(0).tolist()
        print(
            arm,
            ck["step"],
            key,
            "cos",
            round(dot / (b * d) ** 0.5, 4),
            "dit/base norm",
            round((d / b) ** 0.5, 4),
            "negative fraction",
            round(float((m[:, 2] < 0).float().mean()), 3),
            flush=True,
        )


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.25)
    torch.backends.mha.set_fastpath_enabled(False)
    args = json.loads(Path("train_args.json").read_text())
    paths = [
        (k[2:], Path(args[i + 1]))
        for i, k in enumerate(args)
        if k in ("--image", "--video", "--music")
    ]
    packs = tr.MediaPacks(paths, 16, 4, 1981)
    items, counts = tr.prepare(packs.chunks)
    inputs = [tr.load_span(item, 192, "cuda") for item in items]
    register_moe()
    net = (
        AuditModel(AutoConfig.from_pretrained(".", local_files_only=True))
        .requires_grad_(False)
        .cuda()
        .train()
    )
    net.visual.train_one_jump = True
    torch.hub.set_dir(args[args.index("--perceptual-cache") + 1])
    metric = tr.LPIPS(net="squeeze", verbose=False).cuda().eval().requires_grad_(False)
    for p in sys.argv[1:]:
        audit(net, Path(p), items, counts, inputs, metric)
