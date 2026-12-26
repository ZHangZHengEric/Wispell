"""Reproducible 24 kHz mono round trips on disjoint validation recordings."""
import argparse
import json
import random
import math
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from train_standalone_codec import build, load


def selections(cfg, panel="validation"):
    root=Path(cfg.audio_set)
    args=json.loads(Path(cfg.manifests).read_text())
    train=set()
    choices={}
    for split in (('train','validation') if panel=='validation' else ('train',)):
        for row in map(json.loads,(root/(split+'.jsonl')).open()):
            group=row['source']
            path=root/row['audio_path']
            start,end=[round(row[key]*24000) for key in ('start_s','end_s')]
            keys={row['group_id'],group+'/'+row['source_id']}
            # The packed manifest can contain many recordings per WAV.
            if getattr(cfg, 'direct_slots', 64) != 128:
                keys.add(str(path.resolve()))
            if split!=panel:
                train.update(keys)
            else:
                choices.setdefault(group,[]).append((keys,row['source_id'],'audio',path,start,end-start))
        for j,key in enumerate(args):
            if key not in ('--music','--video'):
                continue
            p=Path(args[j+1])
            for row in json.loads(p.read_text())[split]:
                path=p.parent/row['file']
                group='piano' if key=='--music' else 'video'
                keys={str(path.resolve()),group+'/'+row['id']}
                if 'sha256' in row:
                    keys.add(row['sha256'])
                if split!=panel:
                    train.update(keys)
                    continue
                if group=='video' and not row.get('has_audio',False):
                    continue
                length=int(row['seconds']*6) if group=='piano' else row['used_frames']//4
                n=min(48,length)
                choices.setdefault(group,[]).append((keys,row.get('action',row.get('title',row['id'])),
                    group,path,(length-n)//2,n))
    seen=set()
    groups = ['Muse','MusicBench','clotho','piano','video','udio_dataset','sfx-kit']
    if getattr(cfg, 'direct_slots', 64) == 128:
        groups = sorted(choices)
    for group in groups:
        items=choices[group]
        random.Random(1981).shuffle(items)
        print('pool',group,len(items),'overlap',sum(bool(x[0]&train) for x in items),flush=True)
        count=0
        for keys,label,kind,path,start,n in items:
            if keys&(train|seen):
                continue
            if kind=='audio':
                size=min(192000,n)
                start+=(n-size)//2
                n=size
            cfg.span=48
            _,x,valid=load(cfg,(kind,str(path),start,n))
            n=int(valid.sum())
            if not n or not valid[:,:n].all() or x.norm()<1e-8:
                continue
            seen.update(keys)
            count+=1
            yield group,count,label,x[:,:n],str(path.name),start
            if count==5:
                break


def reconstruct(model,x,span):
    enc=dec=None
    result=[]
    for chunk in F.pad(x,(0,-x.size(-1)%4000)).split(span*4000,-1):
        z,enc=model.encode(chunk,enc)
        y,dec=model.decode(z,dec)
        result.append(y)
    return torch.cat(result,-1)[:,:x.size(-1)]


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('dest',type=Path)
    a=parser.parse_args()
    ck=torch.load(a.checkpoint,weights_only=True,mmap=True,map_location='cpu')
    model=build('audio').eval()
    model.load_state_dict(ck['model'])
    cfg=argparse.Namespace(**ck['config'])
    a.dest.mkdir(exist_ok=True)
    print('step',ck['step'])
    with (a.dest/'metrics.jsonl').open('w') as f:
        for group,i,label,x,file,start in selections(cfg):
            y=reconstruct(model,x,16)
            xt=x-x.mean()
            yt=y-y.mean()
            s=xt*(xt*yt).sum()/xt.square().sum().clamp_min(1e-20)
            def db(v,w):
                return 20*math.log10(float(v.norm()/w.norm().clamp_min(1e-12)))
            row=dict(group=group,index=i,label=label,file=file,start=start,seconds=x.numel()/24000,
                     snr=db(x,x-y),si_snr=db(s,yt-s),rms_ratio=float(y.norm()/x.norm()),
                     rms_dbfs=20*math.log10(float(x.square().mean().sqrt())))
            if i==1:
                row['stream_max_diff']=float((reconstruct(model,x,1)-y).abs().max())
            print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
            print(group,i,str(label)[:42],round(row['snr'],2),round(row['rms_ratio'],4),flush=True)
            pair=torch.cat((x,torch.zeros(1,12000),y),-1)
            gain=max(1,float(pair.abs().max()))
            sf.write(a.dest/f'{group}-{i}.wav',(pair/gain).numpy()[0],24000,subtype='PCM_24')


if __name__=='__main__':
    main()
