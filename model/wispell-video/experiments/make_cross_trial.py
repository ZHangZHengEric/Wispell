"""Build an isolated AV experiment against the optimized training entry point."""

from pathlib import Path
import json

p = Path("../learned-av-sttd20")
args = json.loads((p / "args.json").read_text())
m = Path(args[args.index("--video") + 1])
rows = json.loads(m.read_text())["train"][:4]
for row in rows:
    assert row["has_audio"] and row["used_frames"] >= 112
    row.update(file=str(m.parent / row["file"]), start_block=24, target_blocks=4)
Path("sample.json").write_text(json.dumps(dict(train=rows, validation=[])))
Path("empty.json").write_text('{"train":[],"validation":[]}')
s = (p / "sequence_candidate.py").read_text()


def edit(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


edit(
    "def main(a):",
    """def main(a):
    from cross_route import route
    keep=float(os.environ["CROSS_KEEP"])
    assert a.audio_code_weight == 0 and a.temporal and a.prefetch_packs and a.learned_av""",
)
edit(
    "    signature.update(manifests=",
    '    signature["cross_keep"]=keep\n    signature.update(manifests=',
)
edit(
    "        audio = audio_terms(sound.float(), wave, valid, counts)",
    """        audio = audio_terms(sound.float(), wave, valid, counts)
        if condition is not None:
            condition.audio_grad=torch.autograd.grad(audio, condition,retain_graph=True)[0]""",
)
edit(
    "            packed_hidden.backward(proxy.grad)",
    """            audio_delta=torch.cat([h.audio_grad for h in conditions])*a.audio_weight*world
            raw=route(net,packed_hidden,proxy.grad,audio_delta,keep,True)
            with (a.out/"audit.jsonl").open("a") as f:
                print(json.dumps(dict(step=step,**raw)),file=f)""",
)
start = s.index("    spans = packs.pack(pack_id)")
end = s.index("\n\ndef stage_inputs", start)
edit(
    s[start:end],
    """    spans = list(packs.pack(pack_id))
    assert len(spans)==len({span[1]["file"] for span in spans})==4
    if not hasattr(packs,"preloaded"):
        packs.preloaded={}
        for span in spans:
            (item,),counts=prepare([span])
            data=load_span(item,edge,"cpu")
            assert data[-1].reshape(4,-1).any(-1).all() and data[-2].square().mean()>1e-10
            packs.preloaded[span[1]["file"]]=(item,counts,data)
    items,counts,inputs=zip(*(packs.preloaded[span[1]["file"]] for span in spans))
    return items,list(map(sum,zip(*counts))),inputs
""",
)
edit(
    "        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)",
    """        norm=torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if step==1:
            print("GRADS",[(k,float(v.grad.norm())) for k,v in net.named_parameters() if k in ("trunk.gate.weight","fusion.encode.weight","fusion.picture.weight","visual.head.expand.weight","compress.weight","sound.analysis.weight","visual.analysis","sound.synthesis.weight")],float(norm))""",
)
Path("trial.py").write_text(s)
