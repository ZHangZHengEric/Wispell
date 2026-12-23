"""Batch compatible recordings inside one optimizer batch. Preserve clip boundaries."""
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F
import train_mixed_reconstruction as media
from wispell_video.picture_loss import ms_sttd_chunk, joint_picture_loss


class BatchTemporal(nn.Module):
    """Identical temporal filter, with independent two-frame histories."""
    def __init__(self, layer):
        super().__init__()
        self.mix = layer.mix

    def forward(self, x, state):
        b = self.streams
        x = x.unflatten(0, (b, -1))
        prior = x[:, :1].expand(-1,2,-1,-1,-1) if state is None else state
        seq = torch.cat((prior, x), dim=1)
        y = self.mix(seq.transpose(1,2)).transpose(1,2)
        return (x+y).flatten(0,1), seq[:, -2:].detach().clone()


def clip_loss(pred, target, metric):
    # Do not difference the last frame of one recording with the next one's first.
    b, frames = pred.shape[:2]
    x, y = pred.flatten(0,1), target.flatten(0,1)
    if frames == 1:
        return media.image_picture_objective(x, y, metric)[0]
    residual = pred - target
    if b == 1:
        return media.video_picture(x,y,metric)
    from lite_fast import batch_dist
    dist = batch_dist(residual)
    pad = (0, max(0,64-y.shape[-1]),0,max(0,64-y.shape[-2]))
    lp = metric(F.pad(x.clamp(0,1),pad,mode='replicate'),
                F.pad(y,pad,mode='replicate'),normalize=True).mean()
    return joint_picture_loss(dist,lp)


def parallel_step(model, metric, batch, histogram, cap=2400000):
    if hasattr(model, 'temporal') and not isinstance(model.temporal, BatchTemporal):
        model.temporal = BatchTemporal(model.temporal)
        model.smooth = BatchTemporal(model.smooth)
    motion = None
    count = sum(len(x) for _,x in batch)
    groups = defaultdict(list)
    for j,(kind,rgb) in enumerate(batch):
        groups[kind,tuple(rgb.shape)].append((j,rgb))
    losses, scores, frames, stats = [], {}, 0, {}
    for (kind,(n,f,h,w,_)), items in groups.items():
        # Split a single recording only where the original trainer also splits.
        limit = min(n, max(1, 1250000//(f*h*w)))
        group = max(1, cap//(limit*f*h*w))
        for i in range(0,len(items),group):
            subset = items[i:i+group]
            b = len(subset)
            if hasattr(model, 'temporal'):
                model.temporal.streams = model.smooth.streams = b
            rgb = torch.stack([x for _,x in subset]).cuda()
            enc = dec = None
            for k,part in enumerate(rgb.split(limit,dim=1)):
                histogram[b] += 1
                x = part.flatten(0,1).movedim(-1,2).float()/255
                frames += len(x)*f
                with torch.autocast('cuda',torch.bfloat16):
                    z, enc = model.encode(x,enc)
                    opts = {'frames': f} if getattr(model,'explicit_frames',False) else {}
                    y, dec = model.decode(z,(h,w),dec,**opts)
                for (j,_),feat in zip(subset,z.detach().chunk(b)):
                    stats[j,k] = feat
                pred = y.reshape(b,-1,3,h,w)
                gt = x.reshape_as(pred)
                loss = (F.mse_loss(y,x)+clip_loss(pred,gt,metric))*(len(x)/count)
                loss.backward()
                losses.append(loss.detach())
                record = torch.stack([(y.detach().clamp(0,1)-x).square().sum(),x.new_tensor(x.numel())])
                scores[kind] = scores.get(kind,0)+record
                if opts and kind=='video':
                    with torch.no_grad():
                        recon = y.detach().clamp(0,1)
                        d, p = x.diff(dim=1), recon.diff(dim=1)
                        mask = d.abs().mean(2,keepdim=True)>.05
                        active = ((recon[:,1:]-x[:,1:]).square()*mask).sum()
                        parts = torch.stack([active,mask.sum()*3,(d*p).sum(),d.square().sum(),p.square().sum()])
                        motion = parts if motion is None else motion+parts
    for key in sorted(stats):
        model.stats.observe(stats[key])
    logs = {'train/frames':frames,'train/blocks':count}
    for kind,(err,n) in scores.items():
        logs['train_eval/'+kind+'/codec_psnr'] = (10*torch.log10(n/err.clamp_min(1e-12))).item()
    if motion is not None:
        import math
        err,num,dot,d2,p2 = motion.tolist()
        if num:
            logs['train_eval/video/motion_psnr'] = 10*math.log10(num/max(err,1e-12))
        if d2:
            logs['train_eval/video/delta_cosine'] = dot/math.sqrt(max(d2*p2,1e-20))
            logs['train_eval/video/delta_rms_ratio'] = math.sqrt(p2/d2)
    return sum(losses).item(),logs
