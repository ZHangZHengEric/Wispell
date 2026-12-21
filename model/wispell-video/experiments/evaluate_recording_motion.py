"""Evaluate one source-selected motion region in each training recording."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from full_dense_readout import base_grid
from native_transport import NativeHead
from pretrain_visual import read_frames
from profile_train_edges import luminance, measure, select_edges
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_double_edges import count_transitions
from score_flat_seams import count_seams
from score_full_train_projection import load_head
from score_native_detail import sequence_errors
from score_native_transport import predict
from score_sharp_packet import DisplayCodec


def specifications(c):
    specs=[]
    for rec,row in enumerate(c.rows):
        starts=np.unique(np.linspace(1,row["blocks"]-17,9).round().astype(int))
        if starts.min()<1:
            raise ValueError("a recording has fewer than 17 later blocks")
        fields=[c.mass[row["offset"]+s:row["offset"]+s+17].astype("f").reshape(17,36,64).mean(0) for s in starts]
        chosen=np.argsort([g.mean() for g in fields],kind="stable")[round(.75*(len(starts)-1))]
        windows=np.lib.stride_tricks.sliding_window_view(fields[chosen],(9,9))
        mass=windows.mean((-1,-2))
        y,x=np.unravel_index(mass.argmax(),mass.shape)
        specs.append(dict(record=rec,file=row["file"],start=int(starts[chosen]),x=16*int(x),y=16*int(y)))
    return specs


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select","measure"))
    for key in ("cache","specs"):
        p.add_argument(key,type=Path)
    for key in ("root","manifest","base","state","out"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--models",nargs="+",help="name=checkpoint")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    a=p.parse_args()
    c=Corpus(a.cache/"grids")
    if a.action=="select":
        a.specs.write_text(json.dumps(specifications(c),indent=2))
        return
    if not all((a.root,a.manifest,a.base,a.state,a.out,a.models)):
        p.error("measure requires the source manifest, model paths and output directory")
    specs=json.loads(a.specs.read_text())
    if specs!=specifications(c):
        raise ValueError("motion regions do not match source-only selection")
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True)
    dc=DisplayCodec(a.root.parent/"cache/decoder.pt","cuda")
    prior=RegionalGrids(a.cache/"region",dc,c.rows)
    base=load_head(a.base)
    state=torch.load(a.state,weights_only=True,map_location="cuda")
    nets={}
    for entry in a.models:
        name,path=entry.split("=",1)
        net=NativeHead(Path(path).stem.rsplit("-",1)[0]).cuda().eval()
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
        nets[name]=net
    sites=np.arange(2304)
    pos=torch.as_tensor(sites,device="cuda")
    with (a.out/f"metrics-{a.shard}.tsv").open("w",newline="") as stream:
        writer=csv.writer(stream,delimiter="\t",lineterminator="\n")
        writer.writerow(("record","method","source_edges","matched_edges","median_width","source_median_width","moving_pixels","moving_sse_u8","grid_flat","grid_jumps","interior_flat","interior_jumps","single_edges","double_edges","lost_edges","static_boundary_n","static_boundary_sse_u8"))
        for s in specs[a.shard::a.shards]:
            row=c.rows[s["record"]]
            x,y=s["x"],s["y"]
            truth=read_frames(a.manifest.parent/row["file"],4*s["start"],68,native=True,max_edge=1024)[:,y:y+144,x:x+144].copy()
            ims={k:[] for k in ("codec",*nets)}
            for j in range(0,17,2):
                ids=row["offset"]+s["start"]+np.arange(j,min(j+2,17))
                packet,h,z=base_grid(c,prior,base,ids,sites,pos)
                grids={"codec":on_gpu(c.grids[ids]).transpose(0,1)}
                for k,net in nets.items():grids[k]=predict(net,dc,h,z,packet,state)
                for k,g in grids.items():
                    pic=dc.decode(g.transpose(0,1).reshape(-1,36,64,1024))
                    ims[k].append(pic[:,:,y:y+144,x:x+144].permute(0,2,3,1).mul(255).round().byte().cpu().numpy())
            ims={k:np.concatenate(v) for k,v in ims.items()}
            edges=select_edges(truth)
            for k,im in ims.items():
                widths,source,_,detected=measure(luminance(im),edges)
                errors=sequence_errors(truth,im,(x,y))
                flat=count_seams(truth,im,(x,y),16).sum(0).flatten()
                doubles=count_transitions(edges,im)
                writer.writerow((s["record"],k,len(detected),sum(detected),np.median(widths) if widths else "",np.median(source) if source else "",errors["motion_n"],errors["motion_sse"],*flat,*doubles,errors["boundary_time_n"],errors["boundary_time_sse"]))
            if s["record"] in (5,23,42):
                np.savez_compressed(a.out/f"sample-{s['record']}.npz",original=truth,**ims)
            stream.flush()
            print(s["record"],s["file"],flush=True)


if __name__=="__main__":
    main()
