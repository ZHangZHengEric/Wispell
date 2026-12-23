from pathlib import Path
import argparse, random, time, json
from concurrent.futures import ThreadPoolExecutor
import torch
from lite_visual_codec import LiteVisualCodec
import train_standalone_codec as base
from lite_fast import enable_native,fast_step
from bench_codec_batch import Sampler


def main():
    state=torch.load('192/baseline/checkpoint.pt',map_location='cpu',mmap=True,weights_only=True)
    a=argparse.Namespace(**state['config'])
    rows=base.chunks(a)
    random.Random(a.seed).shuffle(rows)
    args=json.loads(Path(a.manifests).read_text())
    torch.hub.set_dir(args[args.index('--perceptual-cache')+1])
    metric=base.media.LPIPS(net='squeeze',verbose=False).eval().cuda().requires_grad_(False)
    print('checkpoint',state['step'])
    with ThreadPoolExecutor(4) as pool:
        data=list(pool.map(lambda r:base.load(a,r),rows[272:368]))
    for mode in ['stock','native','parallel','parallel_native']:
        torch.cuda.empty_cache()
        net=LiteVisualCodec(192).cuda()
        for layer in net.modules():
            if isinstance(layer,torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
        net.load_state_dict(state['model'])
        opt=torch.optim.AdamW(net.parameters(),fused=True)
        opt.load_state_dict(state['opt'])
        if 'native' in mode: enable_native(net)
        sampler=Sampler()
        frames=0
        for i in range(0,len(data),16):
            if i==16:
                torch.cuda.reset_peak_memory_stats()
                t=time.monotonic()
            opt.zero_grad(set_to_none=True)
            batch=data[i:i+16]
            if mode.startswith('parallel'):
                loss,logs=fast_step(net,metric,batch,2400000 if mode=='parallel' else 3500000)
            else:
                loss,logs=base.visual_step(net,metric,batch)
            if i==0:
                g=torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
                if mode=='stock': ref=g
                print('check',mode,loss,logs,'cos',torch.cosine_similarity(g,ref,dim=0).item(),'rel',((ref-g).norm()/ref.norm()).item())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            if i: frames+=logs['train/frames']
        dt=time.monotonic()-t
        sampler.done.set()
        u=[v[1] for v in sampler.samples if v[0]>t+.7]
        print('RESULT',mode,frames,frames/dt,torch.cuda.max_memory_allocated()/2**30,sum(u)/len(u))
        del net,opt

if __name__=='__main__':
    main()
