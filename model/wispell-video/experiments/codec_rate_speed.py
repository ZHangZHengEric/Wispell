"""Paired 512x288, eight-frame training-step replay. Excludes data loading."""
from codec_rate_sweep import *
from wispell_video.continuous_codecs import BalancedVisualCodec


def bench(rate,x,metric):
    torch.manual_seed(1981)
    net=(Lite(rate) if rate else BalancedVisualCodec()).cuda()
    for m in net.modules():
        if isinstance(m,nn.Conv2d):
            m.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.99),weight_decay=.01,fused=True)
    gt=x.flatten(0,1)
    for step in range(16):
        if step==4:
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            if rate:
                y,z=net(x)
            else:
                z,_=net.encode(x)
                y,_=net.decode(z,x.shape[-2:])
                y=y.flatten(0,1)
        loss=F.mse_loss(y,gt)+base.media.video_picture(y,gt,metric)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
    dt=time.perf_counter()-start
    print('SPEED',json.dumps(dict(rate=rate,frame_s=96/dt,ms=dt*1000/12,
                     peak=torch.cuda.max_memory_allocated()/2**30,shape=list(z.shape))))


if __name__=='__main__':
    a=argparse.Namespace(**json.loads(Path('../visual/baseline/config.json').read_text()))
    meta=json.loads(Path(a.manifests).read_text())
    torch.hub.set_dir(meta[meta.index('--perceptual-cache')+1])
    metric=base.media.LPIPS(net='squeeze',verbose=False).eval().cuda().requires_grad_(False)
    rows=base.chunks(a)
    random.Random(1981).shuffle(rows)
    x=next(x for _,x in map(lambda r:base.load(a,r),rows[272:288]) if tuple(x.shape)==(2,4,288,512,3))
    x=x.movedim(-1,2).cuda().float()/255
    for rate in [0,48,96,192,384,768]:
        torch.cuda.empty_cache()
        bench(rate,x,metric)
