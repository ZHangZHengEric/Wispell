"""Train one continuous codec on every valid position of a shuffled manifest."""
import argparse
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import torch
import torch.nn.functional as F

import train_mixed_reconstruction as media
from wispell_video.continuous_codecs import BalancedVisualCodec, ContinuousAudioCodec


def sources(a, split):
    args = json.loads(Path(a.manifests).read_text())
    kinds = ('--image', '--video') if a.kind == 'visual' else ('--music', '--video')
    for i, key in enumerate(args):
        if key not in kinds:
            continue
        path = Path(args[i+1])
        for r in json.loads(path.read_text())[split]:
            file = str(path.parent / r["file"])
            if key == '--image':
                yield 'image', file, 0, 1
            elif key == '--video':
                if a.kind == 'audio':
                    if 'has_audio' not in r:
                        with av.open(file) as c:
                            if not c.streams.audio:
                                continue
                    elif not r['has_audio']:
                        continue
                start = r.get('start_block', 0)
                yield 'video', file, start, r.get('target_blocks', r['used_frames']//4 - start)
            else:
                yield 'piano', file, 0, int(r["seconds"]*6)
    if a.kind == 'audio' and a.audio_set:
        root = Path(a.audio_set)
        with (root / (split+'.jsonl')).open() as f:
            for r in map(json.loads, f):
                assert r['split'] == split
                begin, end = [round(r[k]*24000) for k in ('start_s','end_s')]
                yield 'audio', str(root/r['audio_path']), begin, end-begin


def chunks(a):
    data = []
    for kind, file, start, length in sources(a, 'train'):
        unit = 4000 if kind == 'audio' else 1
        span = unit * a.span
        for i in range(0, length, span):
            data.append((kind, file, start+i, min(span, length-i)))
    return data


def load(a, item):
    kind, file, pos, n = item
    if a.kind == 'visual':
        if kind == 'image':
            frames = media.example('image', Path(file), None, a.edge, 1, 'cpu')[None]
        else:
            frames = media.read_video_window(Path(file), pos, n, a.edge)[1:]
        return kind, frames
    if kind == 'video':
        x, valid = media.aligned_audio(Path(file), pos, n)
    elif kind == 'piano':
        x = media.read_music_blocks(file, pos, n)
        valid = torch.ones_like(x, dtype=torch.bool)
    else:
        import soundfile as sf
        data, rate = sf.read(file, start=pos, frames=n, dtype='float32')
        if rate != 24000 or data.shape != (n,):
            raise ValueError(file)
        x = torch.from_numpy(data)[None]
        valid = torch.ones_like(x, dtype=torch.bool)
    pad = (0, a.span*4000 - x.size(-1))
    return kind, F.pad(x.masked_fill(~valid, 0), pad), F.pad(valid, pad)


def visual_step(model, metric, batch):
    count = sum(len(x) for _, x in batch)
    losses, scores, frames = [], {}, 0
    motion = None
    for kind, rgb in batch:
        enc = dec = None
        # Cap activation memory at large resolutions. Preserve each stream's
        # causal state across microbatches without retaining old graphs.
        limit = max(1, 1250000 // (rgb[0].numel() // 3))
        for part in rgb.split(limit):
            x = part.cuda().movedim(-1, 2).float()/255
            frames += len(x)*x.shape[1]
            with torch.autocast('cuda', torch.bfloat16):
                z, enc = model.encode(x, enc)
                opts = {'frames':x.shape[1]} if getattr(model,'explicit_frames',False) else {}
                y, dec = model.decode(z, x.shape[-2:], dec, **opts)
            model.stats.observe(z)
            pred, gt = y.flatten(0, 1), x.flatten(0, 1)
            pic = (media.image_picture_objective(pred, gt, metric)[0] if kind == 'image'
                   else media.video_picture(pred, gt, metric))
            loss = (F.mse_loss(pred, gt) + pic) * (len(x)/count)
            loss.backward()
            losses.append(loss.detach())
            stats = torch.stack([(pred.detach().clamp(0, 1)-gt).square().sum(), gt.new_tensor(gt.numel())])
            scores[kind] = scores.get(kind, 0) + stats
            if opts and kind=='video':
                with torch.no_grad():
                    recon=y.detach().clamp(0,1)
                    d=x.diff(dim=1)
                    p=recon.diff(dim=1)
                    mask=d.abs().mean(2,keepdim=True)>.05
                    active=((recon[:,1:]-x[:,1:]).square()*mask).sum()
                    parts=torch.stack([active,mask.sum()*3,(d*p).sum(),d.square().sum(),p.square().sum()])
                    motion=parts if motion is None else motion+parts
    logs = {'train/frames': frames, 'train/blocks': count}
    if motion is not None:
        err,num,dot,d2,p2=motion.tolist()
        if num:
            logs['train_eval/video/motion_psnr']=10*math.log10(num/max(err,1e-12))
        if d2:
            logs['train_eval/video/delta_cosine']=dot/math.sqrt(max(d2*p2,1e-20))
            logs['train_eval/video/delta_rms_ratio']=math.sqrt(p2/d2)
    for kind, (err, n) in scores.items():
        logs['train_eval/'+kind+'/codec_psnr'] = (10*torch.log10(n/err.clamp_min(1e-12))).item()
    return sum(losses).item(), logs


def audio_step(model, batch):
    tags, xs, masks = zip(*batch)
    x, valid = torch.cat(xs).cuda(), torch.cat(masks).cuda()
    with torch.autocast('cuda', torch.bfloat16):
        z, _ = model.encode(x)
        y, _ = model.decode(z)
    model.stats.observe(z[valid.view(len(x), -1, 32, 125).all(-1)])
    l1 = ((y-x).abs()*valid).sum()/valid.sum().clamp_min(1)
    spec = 0
    for size in (256, 512, 1024):
        win = torch.hann_window(size, device=x.device)
        def spectrum(signal):
            return torch.stft(signal, size, size//4, window=win, return_complex=True).abs().log1p()
        err = (spectrum(y)-spectrum(x)).abs().mean(1)
        keep = media.audio_windows(valid, size)
        spec = spec + (err*keep).sum()/keep.sum().clamp_min(1)/3
    loss = l1 + .1*spec
    loss.backward()
    logs = {'train/l1': l1.item(), 'train/stft': spec.item(),
            'train/audio_seconds': valid.sum().item()/24000}
    with torch.no_grad():
        for kind in sorted(set(tags)):
            ix = [i for i, k in enumerate(tags) if k == kind]
            ref, est = x[ix][valid[ix]], y[ix][valid[ix]]
            if not ref.numel() or ref.square().sum().item() < 1e-10:
                continue
            key = 'train_eval/'+kind+'/'
            logs[key+'codec_snr'] = (20*torch.log10(ref.norm()/(est-ref).norm().clamp_min(1e-9))).item()
            logs[key+'rms_ratio'] = (est.norm()/ref.norm()).item()
    return loss.item(), logs


def build(kind):
    return BalancedVisualCodec() if kind == 'visual' else ContinuousAudioCodec()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['audio','visual'])
    p.add_argument('--manifests', required=True)
    p.add_argument('--audio-set')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--edge', type=int, default=512)
    p.add_argument('--batch', type=int)
    p.add_argument('--span', type=int)
    p.add_argument('--seed', type=int, default=1981)
    p.add_argument('--warmup', type=int, default=256)
    p.add_argument('--save', type=int, default=256)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--out', default='baseline')
    p.add_argument('--lite-rate',type=int,choices=[48,96,192])
    p.add_argument('--lite-fast',choices=['native','batch','both'])
    p.add_argument('--tiny',choices=['A','B','C','D'])
    a = p.parse_args()
    tiny = vars(a).pop('tiny')
    if tiny and (a.kind!='visual' or a.lite_rate):
        p.error('Select one visual architecture')
    fast = vars(a).pop('lite_fast')
    if fast and not (a.lite_rate or tiny):
        p.error('--lite-fast requires --lite-rate or --tiny')
    lite_rate = vars(a).pop('lite_rate')
    visual = a.kind == 'visual'
    a.span = a.span or (2 if visual else 16)
    a.batch = a.batch or (4 if visual else 8)
    torch.manual_seed(a.seed)
    if tiny:
        from tiny_visual_codec import TinyVisualCodec
        model = TinyVisualCodec(tiny).cuda()
    elif lite_rate:
        if not visual:
            p.error('--lite-rate applies only to visual training')
        from lite_visual_codec import LiteVisualCodec
        model = LiteVisualCodec(lite_rate).cuda()
    else:
        model = build(a.kind).cuda()
    if visual:
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
    data = chunks(a)
    per_epoch = math.ceil(len(data)/a.batch)
    total = per_epoch*a.epochs
    config = {k:v for k,v in vars(a).items() if k not in ('resume','steps','out')}
    config.update(total=total, params=sum(p.numel() for p in model.parameters()),
                  spans=dict(Counter(r[0] for r in data)))
    if lite_rate:
        config['lite_rate']=lite_rate
    if tiny:
        config["tiny"] = tiny
    cursor = 0
    if fast:
        from lite_fast import fast_step,enable_native
        if fast in ('native','both'):
            enable_native(model)
        config['lite_fast']=fast
    opt = torch.optim.AdamW(model.parameters(), betas=(.9,.99), weight_decay=.01, fused=True)
    path = Path(a.out)
    path.mkdir(parents=True, exist_ok=a.resume)
    ck = path/'checkpoint.pt'
    start = 0
    if a.resume:
        state = torch.load(ck, map_location='cpu', weights_only=True, mmap=True)
        old=state['config']
        if fast:
            kept = lambda c:{k:v for k,v in c.items() if k not in ('batch','total','lite_fast')}
            if kept(old)!=kept(config):
                raise ValueError("Unexpected codec/data config change")
            n=len(data)
            e,step_in_epoch=divmod(state['step'],math.ceil(n/old['batch']))
            cursor=state.get('samples',e*n+step_in_epoch*old['batch'])
            epoch,offset=divmod(cursor,n)
            total=state['step']+math.ceil((n-offset)/a.batch)+(a.epochs-epoch-1)*per_epoch
            config['total']=total
            print('Resuming',state['step'],'samples',cursor,flush=True)
        else:
            assert old==config
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        start = state['step']
        del state
    print(json.dumps(config), flush=True)
    (path/'config.tmp').write_text(json.dumps(config))
    (path/'config.tmp').replace(path/'config.json')
    if start>=total:
        return
    if visual:
        args = json.loads(Path(a.manifests).read_text())
        torch.hub.set_dir(args[args.index('--perceptual-cache')+1])
        metric = media.LPIPS(net='squeeze', verbose=False).eval().cuda().requires_grad_(False)
    stop = min(total, a.steps or total)
    def batches():
        if fast:
            from resume_audio_codec import schedule
            yield from schedule(data,cursor,a.epochs,a.seed,a.batch)
            return
        for epoch in range(start//per_epoch, a.epochs):
            order = data.copy()
            random.Random(a.seed+epoch).shuffle(order)
            for i in range(start%per_epoch if epoch == start//per_epoch else 0, per_epoch):
                yield order[i*a.batch:(i+1)*a.batch]
    with ThreadPoolExecutor(4) as pool, (path/'metrics.jsonl').open('a') as f:
        it = batches()
        def prefetch():
            return [pool.submit(load, a, r) for r in next(it)]
        future = prefetch()
        for step in range(start+1, stop+1):
            begin = time.monotonic()
            batch = [v.result() for v in future]
            wait = time.monotonic()-begin
            if step < stop:
                future = prefetch()
            cursor += len(batch)
            progress = cursor/len(data) if fast else step/per_epoch
            rate = (1e-4 if visual else 2e-4)*min(step/a.warmup,1)*(.55+.45*math.cos(math.pi*progress/a.epochs))
            opt.param_groups[0]['lr'] = rate
            opt.zero_grad(set_to_none=True)
            if fast in ('batch','both'):
                loss,logs=fast_step(model,metric,batch,3500000 if fast=='batch' else 4600000)
            else:
                loss, logs = visual_step(model, metric, batch) if visual else audio_step(model, batch)
            if fast:
                logs.update({'train/batch':len(batch),'train/samples':cursor})
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            duration = time.monotonic()-begin
            key = 'frames' if visual else 'audio_seconds'
            logs['train/'+key+'_per_second'] = logs['train/'+key]/duration
            logs.update({'step':step,'train/epoch':progress,'train/loss':loss,
                         'train/seconds':duration,'train/lr':rate,'train/grad':norm.item(),
                         'train/wait':wait,'train/peak_gib':torch.cuda.max_memory_allocated()/2**30})
            line = json.dumps(logs,allow_nan=False)
            print(line, file=f,flush=True)
            if step == start+1 or step <= 3 or step%32==0:
                print(line,flush=True)
            if step in (8,64) or step%a.save==0 or step==stop:
                torch.save(dict(config=config,step=step,**({'samples':cursor} if fast else {}),model=model.state_dict(),opt=opt.state_dict()),ck.with_suffix('.tmp'))
                ck.with_suffix('.tmp').replace(ck)
                if tiny and step in (64,256,768,1024,4096):
                    (path/f'step-{step}.pt').hardlink_to(ck)


if __name__ == '__main__':
    main()
