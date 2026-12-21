"""Compare compression methods over equal update budgets on actual mixed training packs."""

from mixed_quality import instrument
import sys
import json
import os
from pathlib import Path

old = Path("../learned-av-cross10-sttd20")
code = Path("trial.py").read_text()
original = (old / "sequence_candidate.py").read_text()
start = "def load_cpu_pack("
end = "def stage_inputs"
code = (
    code[: code.index(start)]
    + original[original.index(start) : original.index(end)]
    + code[code.index(end) :]
)
code = code.replace(
    "    spans = packs.pack(pack_id)",
    '    spans = packs.pack(pack_id % int(os.environ["PACKS"]))',
)
code = code.replace(
    "        for part, rows in parts.items():",
    """        for part, rows in parts.items():
            if part!="train":continue
            rows=[]
            for pi in range(16):
                for k,r,start,n in packs.pack(pi):
                    if k==kind and (k=="image" or n==4):
                        rows.append(dict(r,start_block=start,target_blocks=n))""",
)
code = code.replace(
    '                    for key, y in (("codec_psnr", rec), ("dit_psnr", pred)):',
    """                    pad=(0,max(0,64-gt.shape[-1]),0,max(0,64-gt.shape[-2]))
                    lp=score.metric(F.pad(pred.float().clamp(0,1),pad,mode="replicate"),F.pad(gt,pad,mode="replicate"),normalize=True)
                    accumulate("lpips",lp.mean(),1)
                    if kind=="video":
                        x=gt.diff(dim=0)
                        y=pred.float().clamp(0,1).diff(dim=0)
                        mask=(x.abs().mean(1,keepdim=True)>10/255).expand_as(x)
                        accumulate("motion_energy",y[mask].square().sum(),x[mask].square().sum())
                        accumulate("motion_diff",(y[mask]-x[mask]).square().sum(),x[mask].square().sum())
                    for key, y in (("codec_psnr", rec), ("dit_psnr", pred)):""",
)
code = code.replace(
    '                if power == 0 and key.endswith("snr"):',
    """                if key in ("lpips","motion_energy","motion_diff"):
                    out[f"fixed_train/{kind}/{key}"]=error/max(1e-15,power)
                    continue
                if power == 0 and key.endswith("snr"):""",
)
code = code.replace(
    '    ck = a.out / "checkpoint.pt"',
    '    score.metric=metric\n    ck = a.out / "checkpoint.pt"',
)
code = code.replace(
    "save = step in (128,512,1024,2048,3072,last,a.stop_after)",
    "save = step in (16,64,128,last)",
)
code = code.replace(
    '    signature["cross_keep"]',
    '    signature["pack_limit"]=int(os.environ["PACKS"])\n    signature["cross_keep"]',
)
code = instrument(code)
args = json.load(open(old / "args.json"))
for key in ("--epochs",):
    j = args.index(key)
    del args[j : j + 2]
for k, v in [
    ("steps", 256),
    ("memory-gib", 11),
    ("warmup", 32),
    ("eval-items", 24),
    ("out", os.environ["ARM"] + os.environ["PACKS"]),
]:
    args[args.index("--" + k) + 1] = str(v)
sys.argv = ["scale", *args, "--offline"]
exec(compile(code, "scale", "exec"), {"__name__": "__main__", "__file__": "scale.py"})
