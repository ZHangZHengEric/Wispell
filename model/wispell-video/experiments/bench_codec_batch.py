"""Single-GPU replay. No writes to training directories or SwanLab."""
import argparse
import json
import random
import time
import threading
import os
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import torch
import pynvml as nv
import train_standalone_codec as base


class Sampler:
    def __init__(self):
        nv.nvmlInit()
        self.device = nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"].encode())
        self.samples = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.done.wait(.2):
            u = nv.nvmlDeviceGetUtilizationRates(self.device)
            self.samples.append((time.monotonic(), u.gpu, nv.nvmlDeviceGetMemoryInfo(self.device).used))


def feed(a, rows, size, workers, depth, pinned):
    # A second executor preserves batch order while the readers work ahead.
    with ThreadPoolExecutor(workers) as io, ThreadPoolExecutor(1) as stage:
        stream = torch.cuda.Stream() if pinned else None

        def collect(futures):
            batch = [f.result() for f in futures]
            if not pinned:
                return batch, None
            tags, xs, masks = zip(*batch)
            with torch.cuda.stream(stream):
                x, m = [torch.cat(u).pin_memory().cuda(non_blocking=True) for u in (xs, masks)]
                event = stream.record_event()
            return list(zip(tags, x.split(1), m.split(1))), event

        pending = []
        for i in range(0, len(rows)+depth*size, size):
            if i < len(rows):
                pending.append(stage.submit(collect, [io.submit(base.load, a, r)
                                                       for r in rows[i:i+size]]))
            if i >= depth*size:
                batch, event = pending.pop(0).result()
                if event is not None:
                    curr = torch.cuda.current_stream()
                    curr.wait_event(event)
                    for _, x, m in batch:
                        x.record_stream(curr)
                        m.record_stream(curr)
                yield batch


def setup(kind):
    state = torch.load(kind+'.pt', map_location='cpu', mmap=True, weights_only=True)
    a = argparse.Namespace(**state['config'])
    net = base.build(kind).cuda()
    if kind == 'visual':
        for layer in net.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
    net.load_state_dict(state['model'])
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    opt.load_state_dict(state['opt'])
    metric = None
    if kind == 'visual':
        args = json.loads(Path(a.manifests).read_text())
        torch.hub.set_dir(args[args.index('--perceptual-cache')+1])
        metric = base.media.LPIPS(net='squeeze', verbose=False).eval().cuda().requires_grad_(False)
    return net, opt, metric, a, state['step']


def bench(mode, count, offset, warm):
    kind = 'audio' if mode.startswith('a') else 'visual'
    torch.manual_seed(1981)
    net, opt, metric, a, step = setup(kind)
    rows = base.chunks(a)
    random.Random(a.seed).shuffle(rows)
    size, workers, depth, pinned = {
        'a8':(8,4,1,False), 'a64':(64,4,1,False), 'a64p':(64,12,4,True), 'a64q':(64,4,5,True), 'a64r':(64,4,5,False),
        'v4':(4,4,1,False), 'v16':(16,4,1,False)}[mode]
    rows = rows[offset:offset+warm+count]
    assert len(rows)==warm+count and count%size==warm%size==0
    print('BEGIN',mode,step,Counter(x[0] for x in rows[warm:]),flush=True)
    sampler = Sampler()
    it = feed(a, rows, size, workers, depth, pinned)
    histogram = Counter()
    if mode=='v16':
        from codec_parallel import parallel_step
    units = wait = 0
    losses = []
    for i in range(0,len(rows),size):
        if i == warm:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
        t = time.monotonic()
        batch = next(it)
        spent = time.monotonic()-t
        opt.zero_grad(set_to_none=True)
        if kind == 'audio':
            loss, logs = base.audio_step(net,batch)
        elif mode == 'v4':
            loss, logs = base.visual_step(net,metric,batch)
        else:
            loss, logs = parallel_step(net,metric,batch,histogram if i>=warm else Counter())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        if i>=warm:
            wait += spent
            units += logs['train/audio_seconds' if kind=='audio' else 'train/frames']
            losses.append(loss)
        if i==0 or i==warm or (i+size)%(8*size)==0:
            print(mode, i+size, round(loss,5), round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    end = time.monotonic()
    sampler.done.set()
    samples = [s for s in sampler.samples if start+.8<=s[0]<=end]
    dt = end-start
    print('RESULT',json.dumps(dict(mode=mode,checkpoint=step,count=count,offset=offset,
          units=units,elapsed=dt,rate=units/dt,step_ms=dt*1000/len(losses),wait_pct=100*wait/dt,
          util=sum(s[1] for s in samples)/len(samples),n=len(samples),
          low_pct=100*sum(s[1]<90 for s in samples)/len(samples),
          allocated=torch.cuda.max_memory_allocated()/2**30,
          reserved=torch.cuda.max_memory_reserved()/2**30,
          device_peak=max(s[2] for s in samples)/2**30,
          loss=sum(losses)/len(losses),groups=histogram)),flush=True)
    it.close()


if __name__=='__main__':
    import sys
    for mode in sys.argv[1].split(','):
        torch.cuda.empty_cache()
        bench(mode,*map(int,sys.argv[2:]))
