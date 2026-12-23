"""Video-only paired bottleneck experiment. Run in the isolated GPU replay directory."""
import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
import train_standalone_codec as base
from wispell_video.continuous_codecs import Residual, Temporal, down, up, Axial, Attn


class Axis(Axial):
    def __init__(self):
        nn.Module.__init__(self)
        self.spatial, self.time = Attn(224), Attn(224)


class Lite(nn.Module):
    """One independent stream per forward. Four frames per block."""
    specs = {48:(2,16,32),96:(4,16,32),192:(4,16,16),
             384:(4,32,32),768:(4,32,16)}

    def __init__(self, rate):
        super().__init__()
        t,s,c = self.specs[rate]
        self.t, self.factor, self.s = 4//t, s//16, s
        self.stem = nn.Sequential(nn.Conv2d(3,32,3,padding=1),Residual(32),down(32,64),down(64,96))
        self.temporal = Temporal(96)
        self.pair = nn.Conv2d(192,128,1)
        self.encoder = nn.Sequential(down(128,160),down(160,224))
        self.enc_attn = Axis()
        self.head = nn.Sequential(Residual(224),Residual(224),nn.GroupNorm(32,224),nn.SiLU())
        self.dec_attn = Axis()
        self.decoder = nn.Sequential(Residual(224),Residual(224),up(224,160),up(160,128))
        self.split = nn.Conv2d(128,192,1)
        self.smooth = Temporal(96)
        self.rgb = nn.Sequential(up(96,64),up(64,32),Residual(32),nn.GroupNorm(32,32),
                                 nn.SiLU(),nn.Conv2d(32,3,3,padding=1))
        width = 224*(2//self.t)*self.factor**2
        self.compress = nn.Conv2d(width,c,1)
        self.expand = nn.Conv2d(c,width,1)

    def encode(self,x):
        n,f,_,h,w=x.shape
        assert f==4
        x=F.pad(x.flatten(0,1)-.5,(0,-w%self.s,0,-h%self.s),mode='replicate')
        x,_=self.temporal(self.stem(x.contiguous(memory_format=torch.channels_last)),None)
        x=self.pair(x.unflatten(0,(-1,2)).flatten(1,2))
        x=self.head(self.enc_attn(self.encoder(x),2))
        x=x.unflatten(0,(-1,2//self.t)).flatten(1,2)
        if self.factor>1:
            x=F.pixel_unshuffle(x,self.factor)
        return self.compress(x).unflatten(0,(n,self.t))

    def decode(self,z,h,w):
        x=self.expand(z.flatten(0,1))
        if self.factor>1:
            x=F.pixel_shuffle(x,self.factor)
        x=x.unflatten(1,(-1,224)).flatten(0,1)
        x=self.split(self.decoder(self.dec_attn(x,2)))
        x,_=self.smooth(x.unflatten(1,(2,96)).flatten(0,1),None)
        return (self.rgb(x.contiguous(memory_format=torch.channels_last)).float()+.5)[...,:h,:w]

    def forward(self,x):
        z=self.encode(x)
        return self.decode(z,*x.shape[-2:]), z


def data(a):
    rows=[r for r in base.chunks(a) if r[0]=='video' and r[-1]==2]
    random.Random(1981).shuffle(rows)
    clips=[]
    with ThreadPoolExecutor(4) as pool:
        for _,r in pool.map(lambda r:base.load(a,r),rows[:96]):
            if min(r.shape[2:4])>=128:
                clips.append(r.movedim(-1,2).cuda().float()/255)
            if len(clips)==64:
                break
    assert len(clips)==64
    def crop(x):
        score=x.flatten(0,1).diff(dim=0).abs().mean((0,1))
        grid=F.avg_pool2d(score[None,None],128,stride=16)[0,0]
        i,j=divmod(grid.argmax().item(),grid.size(1))
        return x[...,i*16:i*16+128,j*16:j*16+128].contiguous()
    return clips,[crop(x) for x in clips]


@torch.no_grad()
def evaluate(net, clips, out, name, metric):
    stats=[]
    for i,x in enumerate(clips):
        with torch.autocast('cuda',torch.bfloat16):
            y,z=net(x)
        y=y.clamp(0,1)
        gt=x.flatten(0,1)
        e=(gt-y).square()
        d=x.diff(dim=1).flatten(0,1)
        p=y.unflatten(0,(-1,4)).diff(dim=1).flatten(0,1)
        mask=d.abs().mean(1,keepdim=True)>.05
        motion=e.unflatten(0,(-1,4))[:,1:].flatten(0,1)
        stats.append(torch.stack([e.sum(),e.new_tensor(e.numel()),(motion*mask).sum(),
                   mask.sum()*3,(p*d).sum(),p.square().sum(),d.square().sum(),
                   metric(y,gt,normalize=True).mean(),e.new_tensor(z.numel())]))
        if i<8:
            Image.fromarray((y[[0,1,2,3]].permute(0,2,3,1).reshape(-1,y.shape[-1],3)*255).round().byte().cpu().numpy()).save(out/f'{name}{i}.png')
    err,n,active,num,dot,p2,d2,lp,nz=torch.stack(stats).double().sum(0).tolist()
    return dict(psnr=10*math.log10(n/err),motion_psnr=10*math.log10(num/active),
                cosine=dot/math.sqrt(p2*d2),amplitude=math.sqrt(p2/d2),
                lpips=lp/len(clips),actual_ratio=n/nz)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('rates',type=str)
    p.add_argument('steps',type=int)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True)
    a=argparse.Namespace(**json.loads(Path('../visual/baseline/config.json').read_text()))
    meta=json.loads(Path(a.manifests).read_text())
    torch.hub.set_dir(meta[meta.index('--perceptual-cache')+1])
    metric=base.media.LPIPS(net='squeeze',verbose=False).eval().cuda().requires_grad_(False)
    full,crops=data(a)
    for i,x in enumerate(crops[:8]):
        Image.fromarray((x[0].permute(0,2,3,1).reshape(-1,128,3)*255).round().byte().cpu().numpy()).save(args.out/f'ref{i}.png')
    order=[]
    for k in range(math.ceil(args.steps/64)):
        ids=list(range(64))
        random.Random(1981+k).shuffle(ids)
        order.extend(ids)
    for rate in map(int,args.rates.split(',')):
        out=args.out/str(rate)
        out.mkdir()
        torch.manual_seed(1981)
        net=Lite(rate).cuda()
        for layer in net.modules():
            if isinstance(layer,nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
        params=sum(p.numel() for p in net.parameters())
        print('START',rate,params)
        opt=torch.optim.AdamW(net.parameters(),betas=(.9,.99),weight_decay=.01,fused=True)
        torch.cuda.reset_peak_memory_stats()
        with (out/'train.jsonl').open('x') as f:
            for step,idx in enumerate(order[:args.steps],1):
                if step==17:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                opt.param_groups[0]['lr']=2e-4*min(step/32,1)*(.55+.45*math.cos(math.pi*step/args.steps))
                opt.zero_grad(set_to_none=True)
                x=crops[idx]
                with torch.autocast('cuda',torch.bfloat16):
                    y,z=net(x)
                target=x.flatten(0,1)
                mse=F.mse_loss(y,target)
                loss=mse+base.media.video_picture(y,target,metric)
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                row=dict(step=step,loss=loss.item(),psnr=-10*math.log10(mse.item()),grad=g.item())
                print(json.dumps(row),file=f,flush=True)
                if step%128==0:
                    print(rate,row)
        dt=time.perf_counter()-start
        result=dict(rate=rate,params=params,steps=args.steps,frames_s=(args.steps-16)*8/dt,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30)
        net.eval()
        result['crop']=evaluate(net,crops,out,'crop',metric)
        result['full']=evaluate(net,full,out,'full',metric)
        print('RESULT',json.dumps(result))
        (out/'result.json').write_text(json.dumps(result,indent=2))
        torch.save(net.state_dict(),out/'model.pt')
        del net,opt


if __name__=='__main__':
    main()
