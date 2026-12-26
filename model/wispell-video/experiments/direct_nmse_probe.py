"""Read-only Direct checkpoint evaluation for the existing SwanLab probe sink."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
import soundfile as sf
from audio_direct_stage import DirectStage
from wispell_video.continuous_codecs import ContinuousAudioCodec


@torch.inference_mode()
def prepare(root, cfg):
    base = Path(cfg['audio_set'])
    wanted = [r for r in json.loads((root/'panel.json').read_text()) if r[0]=='train']
    names = {r[2] for r in wanted}
    paths = {}
    with (base/'train.jsonl').open() as stream:
        for row in map(json.loads, stream):
            path = base/row['audio_path']
            if path.name in names:
                assert paths.setdefault(path.name,path)==path
    waves = []
    for _,_,name,start,n in wanted:
        x,sr = sf.read(paths[name], start=start, frames=n*4000, dtype='float32')
        assert sr==24000 and x.shape==(n*4000,)
        waves.append(torch.nn.functional.pad(torch.from_numpy(x),(0,192000-len(x))))
    codec=ContinuousAudioCodec().eval().cuda()
    codec.load_state_dict(torch.load(cfg['codec'],map_location='cpu',weights_only=True)['model'])
    wave=torch.stack(waves).cuda()
    def encode(x):
        return torch.cat([codec.stats.normalize(codec.encode(b)[0]) for b in x.split(4 if x.size(1)>4000 else 128)])
    warm=encode(wave)
    cold=encode(wave.reshape(-1,4000)).reshape_as(warm)
    pos=torch.arange(48,device='cuda')
    mask=(pos[None]<torch.tensor([r[-1] for r in wanted],device='cuda')[:,None]) & (pos[None]>0)
    print('recordings',len(waves),'paired blocks',int(mask.sum()),flush=True)
    return warm.cpu(),cold.cpu(),mask.cpu()


@torch.inference_mode()
def score(ck, data):
    cfg=ck['config']
    model=DirectStage(cfg['sequence'],cfg['history_blocks'],cfg['direct_slots']).eval().cuda()
    model.load_state_dict(ck['model'])
    warm,cold,mask=[x.cuda() for x in data]
    panel={}
    for name,z in [('local',cold),('context',warm)]:
        seg=torch.arange(z.size(1),device='cuda').expand(*z.shape[:2]).contiguous()
        if name=='context':
            seg.zero_()
        values=[]
        for k in cfg['rates']:
            parts=[]
            for zz,ss in zip(z.split(4),seg.split(4)):
                err=model(zz,torch.full_like(ss,k),ss)[0]
                parts.append(err/(zz.square().mean((-1,-2))+1e-6))
            values.append(torch.cat(parts)[mask].mean().item())
        panel['loss/panel_'+name+'_det_nmse']=values
    return dict(step=ck['step'],direct_panel=panel,blocks=int(mask.sum()),eps=1e-6)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('pid',type=int)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    root=args.root
    dest=root/'probe.jsonl'
    seen={r['step'] for r in map(json.loads,dest.open()) if 'eps' in r} if dest.exists() else set()
    files={}
    data=None
    while True:
        pending={}
        for p in [root/'epoch-0.pt',root/'best-direct.pt',root/'latest.pt']:
            if not p.exists() or files.get(p)==p.stat().st_ino:
                continue
            files[p]=p.stat().st_ino
            ck=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
            if ck['step'] not in seen:
                pending[ck['step']]=ck
        for step,ck in sorted(pending.items()):
            if data is None:
                data=prepare(root,ck['config'])
            result=score(ck,data)
            with dest.open('a') as f:
                f.write(json.dumps(result,allow_nan=False)+'\n')
            print(result,flush=True)
            seen.add(step)
        if args.once or not Path('/proc',str(args.pid)).exists():
            break
        time.sleep(10)


if __name__=='__main__':
    main()
