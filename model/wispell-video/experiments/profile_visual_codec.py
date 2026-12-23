"""Standalone codec GPU replay, run in the offline benchmark directory."""
from collections import Counter
import sys
import torch
import bench_codec_batch as bench
from bench_codec_batch import base, random


def native(self,x):
    with torch.autocast("cuda", enabled=False):
        return torch.nn.functional.group_norm(x,self.num_groups,self.weight.to(x.dtype),self.bias.to(x.dtype),self.eps)


def configure(net, mode):
    for name,m in net.named_modules():
        if isinstance(m,torch.nn.GroupNorm) and (mode=='native' or
                (mode=='high' and name.startswith(('rgb.1.','rgb.2.','rgb.3','stem.1.')))):
            m.forward = native.__get__(m)


def profile():
    net,opt,metric,a,_ = bench.setup('visual')
    rows=base.chunks(a)
    random.Random(a.seed).shuffle(rows)
    batch=[base.load(a,r) for r in rows[272:288]]
    item=next(x for x in batch if tuple(x[1].shape)==(2,4,288,512,3))
    for mode in ('stock','high','native'):
        configure(net,mode)
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        loss,logs=base.visual_step(net,metric,batch)
        grad=torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
        if mode=='stock':
            ref=grad
        print('CHECK',mode,loss,logs,'cos',torch.nn.functional.cosine_similarity(ref,grad,dim=0).item(),'rel_l2',((ref-grad).norm()/ref.norm()).item(),'peak',torch.cuda.max_memory_allocated()/2**30)
        if mode=='high':
            continue
        opt.zero_grad(set_to_none=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
            base.visual_step(net,metric,[item])
            torch.cuda.synchronize()
        stats=Counter()
        for e in prof.key_averages(group_by_input_shape=True):
            us=e.self_device_time_total
            if us>0:
                stats[e.key]+=us/1000
        print(mode,'total_ms',sum(stats.values()),stats.most_common(16))
        for e in sorted(prof.key_averages(group_by_input_shape=True), key=lambda v:-v.self_device_time_total)[:10]:
            print(e.key,e.input_shapes[:2],round(e.self_device_time_total/1000,3))


if __name__=='__main__':
    if len(sys.argv)==1:
        profile()
    else:
        setup=bench.setup
        for mode in sys.argv[1].split(','):
            def configured(kind):
                result=setup(kind)
                configure(result[0],mode)
                return result
            bench.setup=configured
            torch.cuda.empty_cache()
            print('MODE', mode)
            bench.bench('v4',*map(int,sys.argv[2:]))
