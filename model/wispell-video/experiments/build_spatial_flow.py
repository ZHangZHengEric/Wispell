"""Run in a new experiment directory next to the frozen production snapshot."""

from pathlib import Path
import json

old = Path("../learned-av-cross10-sttd20")
args = json.loads((old / "args.json").read_text())
m = Path(args[args.index("--image") + 1])
rows = json.loads(m.read_text())["train"][:4]
for row in rows:
    row["file"] = str(m.parent / row["file"])
    if "references" in row:
        row["references"] = [str(m.parent / r) for r in row["references"]]
Path("images.json").write_text(json.dumps(dict(train=rows, validation=[])))
for k, v in [
    ("--image", "images.json"),
    ("--music", "../av-cross-512/empty.json"),
    ("--length", "20"),
    ("--steps", "4096"),
    ("--image-repeat", "1"),
    ("--eval-every", "128"),
    ("--eval-items", "4"),
    ("--memory-gib", "11"),
]:
    args[args.index(k) + 1] = v
for k in ["--epochs", "--video", "--video"]:
    j = args.index(k)
    del args[j : j + 2]
args += ["--video", "../av-cross-512/sample.json", "--offline"]
Path("options.json").write_text(json.dumps(args))


def write(file, source, edits):
    s = source.read_text()
    for a, b in edits:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    compile(s, file, "exec")
    Path(file).write_text(s)


write(
    "train_joint_velocity.py",
    old / "train_joint_velocity.py",
    [
        (
            """                mid = noise + 0.5 * self.head(cond, noise, t.new_zeros(b), noise)
                final = mid + 0.5 * self.head(cond, mid, t.new_full((b,), 0.5), noise)""",
            """                final = self.head.solve(cond,noise)""",
        )
    ],
)
ss = Path("../still_and_sound.py")
if (old / ss.name).exists():
    ss = old / ss.name
write(
    "still_and_sound.py",
    ss,
    [
        (
            """        mid = noise + 0.5 * self.head(
            prepared, noise, noise.new_zeros(len(condition)), noise
        )
        final = mid + 0.5 * self.head(
            prepared, mid, noise.new_full((len(condition),), 0.5), noise
        )""",
            "        final = self.head.solve(prepared,noise)",
        )
    ],
)
write(
    "trial.py",
    old / "sequence_candidate.py",
    [
        (
            "            net=LearnedMedia(",
            """            from spatial_flow_trial import TrialMedia
            torch.backends.mha.set_fastpath_enabled(False)
            signature["arm"]=os.environ["ARM"]
            net=TrialMedia(os.environ["ARM"],""",
        ),
        (
            "    spans = packs.pack(pack_id)",
            """    spans = list(packs.pack(pack_id))
    assert len(spans)==8 and len({r[1]["file"] for r in spans})==8
    if not hasattr(packs,"fixed"):
        packs.fixed={}
        for span in spans:
            (item,),counts=prepare([span])
            packs.fixed[span[1]["file"]]=(item,counts,load_span(item,edge,"cpu"))
    items,counts,inputs=zip(*(packs.fixed[r[1]["file"]] for r in spans))
    return items,list(map(sum,zip(*counts))),inputs""",
        ),
        (
            "        opt.step()",
            """        if step==1:
            for name,p in net.named_parameters():
                if name.startswith(("reader.","visual.head.writer.")) or name in ("compress.weight","visual.head.core.output.4.weight"):
                    assert p.grad is not None and torch.isfinite(p.grad).all(),name
            print("grad-ok",float(net.compress.weight.grad.norm()),flush=True)
        opt.step()""",
        ),
        (
            "        save = step % a.eval_every == 0 or step in (last, a.stop_after)",
            "        save = step in (128,512,1024,2048,3072,last,a.stop_after)",
        ),
        (
            "            atomic_save(",
            "            if step==last or step in (512,1024,2048,3072): atomic_save(",
        ),
    ],
)
write(
    "cross_route.py",
    old / "cross_route.py",
    [
        (
            "    before = [",
            '    extra=tuple(net.reader.parameters()) if hasattr(net,"reader") else ()\n    params=params+extra\n    before = [',
        ),
        (
            'zip(("compress", "visual", "sound"), params)',
            'zip(("compress", "visual", "sound")+("reader",)*len(extra), params)',
        ),
        ("if i < 2 else", "if i != 2 else"),
        ("p.grad = before[i] + own + keep * foreign", "p.grad.copy_(before[i] + own + keep * foreign)"),
    ],
)
