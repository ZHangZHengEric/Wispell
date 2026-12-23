"""Resume an audio-only run across batch changes, retaining the shuffled sample cursor."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import time

import torch
import train_standalone_codec as base


def schedule(rows, cursor, epochs, seed, batch):
    epoch, offset = divmod(cursor, len(rows))
    for e in range(epoch, epochs):
        order = rows.copy()
        random.Random(seed + e).shuffle(order)
        for i in range(offset, len(order), batch):
            yield order[i:i + batch]
        offset = 0


def prefetch(a, batches, depth):
    stream = torch.cuda.Stream()
    def stage(tasks):
        tags, xs, masks = zip(*(job.result() for job in tasks))
        with torch.cuda.stream(stream):
            x, m = [torch.cat(u).pin_memory().cuda(non_blocking=True) for u in (xs, masks)]
            return list(zip(tags, x.split(1), m.split(1))), stream.record_event()

    pending = deque()
    with ThreadPoolExecutor(4) as io, ThreadPoolExecutor(1) as queue:
        def enqueue():
            rows = next(batches, None)
            if rows:
                pending.append(queue.submit(stage, [io.submit(base.load, a, r) for r in rows]))
        for _ in range(depth+1):
            enqueue()
        while pending:
            batch, ready = pending.popleft().result()
            curr = torch.cuda.current_stream()
            curr.wait_event(ready)
            for _, x, m in batch:
                x.record_stream(curr)
                m.record_stream(curr)
            yield batch
            enqueue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='baseline', type=Path)
    p.add_argument('--batch', default=64, type=int)
    p.add_argument('--depth', default=5, type=int)
    p.add_argument('--test-steps', type=int, default=0)
    args = p.parse_args()
    path = args.out
    ck = path/'checkpoint.pt'
    state = torch.load(ck, map_location='cpu', weights_only=True, mmap=True)
    cfg = state['config'].copy()
    a = argparse.Namespace(**cfg)
    assert a.kind == 'audio' and args.depth > 0 and args.batch > 0
    torch.manual_seed(a.seed)
    data = base.chunks(a)
    assert Counter(r[0] for r in data) == a.spans
    n = len(data)
    start = state['step']
    if 'samples' in state:
        cursor = state['samples']
    else:
        e, i = divmod(start, math.ceil(n/a.batch))
        cursor = e*n+i*a.batch
    batch = args.batch
    epoch, offset = divmod(cursor, n)
    total = start + math.ceil((n-offset)/batch) + (a.epochs-epoch-1)*math.ceil(n/batch)
    cfg.update(batch=batch, total=total, prefetch=args.depth)
    print('resume',start,'samples',cursor,'epoch',cursor/n,'total',total,flush=True)
    model = base.build('audio').cuda()
    model.load_state_dict(state['model'])
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    opt.load_state_dict(state['opt'])
    del state
    if not args.test_steps:
        with (path/'metrics.jsonl').open() as hist:
            assert json.loads(deque(hist, maxlen=1)[0])['step'] == start
        tmp = path/'config.tmp'
        tmp.write_text(json.dumps(cfg))
        tmp.replace(path/'config.json')
    batches = schedule(data, cursor, a.epochs, a.seed, batch)
    it = prefetch(a, batches, args.depth)
    stop = min(total, start+args.test_steps) if args.test_steps else total
    with (path/('trial.jsonl' if args.test_steps else 'metrics.jsonl')).open('a') as f:
        for step in range(start+1, stop+1):
            begin = time.monotonic()
            items = next(it)
            wait = time.monotonic()-begin
            cursor += len(items)
            progress = cursor/n
            rate = 2e-4*min(step/a.warmup,1)*(.55+.45*math.cos(math.pi*progress/a.epochs))
            opt.param_groups[0]['lr'] = rate
            opt.zero_grad(set_to_none=True)
            loss, logs = base.audio_step(model,items)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            duration = time.monotonic()-begin
            logs.update({'step':step,'train/epoch':progress,'train/batch':len(items),
                         'train/samples':cursor,'train/loss':loss,'train/seconds':duration,
                         'train/audio_seconds_per_second':logs['train/audio_seconds']/duration,
                         'train/lr':rate,'train/grad':norm.item(),'train/wait':wait,
                         'train/peak_gib':torch.cuda.max_memory_allocated()/2**30})
            line = json.dumps(logs,allow_nan=False)
            print(line,file=f,flush=True)
            if step==start+1 or step%32==0:
                print(line,flush=True)
            if not args.test_steps and (step%a.save==0 or step==stop):
                torch.save(dict(config=cfg,step=step,samples=cursor,model=model.state_dict(),
                                opt=opt.state_dict()),ck.with_suffix('.tmp'))
                ck.with_suffix('.tmp').replace(ck)
    it.close()


if __name__ == '__main__':
    main()
