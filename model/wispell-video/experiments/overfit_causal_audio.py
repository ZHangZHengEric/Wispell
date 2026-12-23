"""Three-song memorization and sampler diagnostics for causal FSQ."""
import os, time, math, argparse, hashlib, json
from pathlib import Path
import torch
import soundfile as sf
import numpy as np
from eval_audio_prefix import decode_batch
from train_audio_flow import MultiMel, CausalAudioTokenizer, ContinuousAudioCodec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--codec', required=True)
    p.add_argument('--refs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--group', choices=list('EFG'), required=True)
    p.add_argument('--steps', type=int, default=4096)
    p.add_argument('--reset-prob', type=float, default=0.)
    a = p.parse_args()
    root = a.out
    root.mkdir(exist_ok=False, parents=True)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(41)
    x = []
    for i in range(1,4):
        s, sr = sf.read(a.refs / f'{i}-ref.wav',dtype='float32')
        assert sr == 24000 and len(s)%4000 == 0
        x.append(s)
    x = torch.tensor(np.stack(x),device='cuda')
    c = ContinuousAudioCodec()
    c.load_state_dict(torch.load(a.codec, map_location='cpu', weights_only=True)['model'])
    c.requires_grad_(False).eval().cuda()
    z = c.stats.normalize(c.encode(x)[0])
    mel = MultiMel().cuda()
    m = CausalAudioTokenizer(128,True,a.group=='G').cuda()
    h = hashlib.sha256()
    for name, param in m.named_parameters():
        if 'deterministic_marker' not in name:
            h.update(param.detach().cpu().numpy().tobytes())
    print('init',h.hexdigest(),z.shape)
    seg = torch.zeros(z.shape[:2],device='cuda',dtype=torch.long)
    if a.reset_prob:
        # Re-encode suffixes with an empty codec state for genuinely cold starts.
        length = z.shape[1]
        positions = torch.arange(length, device=z.device).expand_as(seg)
        songs = torch.arange(len(x), device=z.device)[:, None]
        suffixes = z.new_zeros(len(x), length, length, 32, 128)
        for j in range(length):
            suffixes[:,j,j:] = c.stats.normalize(c.encode(x[:,j*4000:])[0])
        resets = torch.Generator(device=z.device).manual_seed(7301)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9,0.95), fused=True)
    torch.manual_seed(41)

    @torch.no_grad()
    def evaluate(step):
        m.eval()
        ids = m.encode(z)
        rates = [4,8,32]
        e = torch.cat([torch.randn(z.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
                       for seed in (71,72,73)])
        counts = ids.new_tensor(rates).repeat_interleave(len(e))
        results = {}
        starts = [('normal',0.,e)]
        if step==a.steps:
            starts += [('late',.1,e),('scaled',.1,.9*e),('oracle',.1,.9*e+.1*z.repeat(3,1,1,1))]
        for tag,t0,noise in starts:
            out = decode_batch(m,ids.repeat(9,1,1),counts,noise.repeat(3,1,1,1),start=t0)
            for k,latent in zip(rates,out.chunk(len(rates))):
                w = c.decode(c.stats.restore(latent))[0]
                target = x.repeat(3,1)
                snr = 10*torch.log10(target.square().sum(-1)/(w-target).square().sum(-1).clamp_min(1e-10))
                results[f'{tag}/snr_{k}'] = snr.mean().item()
                results[f'{tag}/mel_{k}'] = mel(w,target).mean().item()
                if step==a.steps and tag!='oracle':
                    for i,row in enumerate(w[:3]):
                        sf.write(root/f'{i+1}-{tag}-{k}.wav',row.cpu().numpy(),24000,subtype='FLOAT')
        m.train()
        return results

    tic = time.monotonic()
    for step in range(1,a.steps+1):
        lr = 3e-4*min(1.,step/200)*(.1+.45*(1+math.cos(math.pi*step/a.steps)))
        opt.param_groups[0]['lr'] = lr
        keep = torch.randint(1,33,seg.shape,device='cuda')
        keep.masked_fill_(torch.rand(seg.shape,device='cuda')<.25,32)
        t = torch.rand(seg.shape,device='cuda')
        eps = torch.randn_like(z)
        special = torch.rand_like(t)<.25
        if a.group=='F':
            t.masked_fill_(special,0.)
        opt.zero_grad(set_to_none=True)
        train_z, train_seg = z, seg
        if a.reset_prob:
            cuts = torch.rand(seg.shape, generator=resets, device=z.device)<a.reset_prob
            train_seg = (cuts * positions).cummax(dim=1).values
            train_z = suffixes[songs, train_seg, positions]
        with torch.autocast('cuda',torch.bfloat16):
            err,_,est = m(train_z,keep,t,eps,train_seg,special if a.group=='G' else None,endpoint=True)
            w = c.decode(c.stats.restore(est.reshape(-1,1,32,128)))[0]
        spectral = mel(w,x.reshape(-1,4000)).mean()
        loss = err.mean()+.2*spectral
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%100==0 or step in (256,512,1024,2048,a.steps):
            row = {'step':step,'train/lr':lr,'train/loss':loss.item(),'train/grad_norm':norm.item(),
                   'train/regression_mse':err.mean().item(),'train/log_mel':spectral.item()}
            if step in (256,512,1024,2048,a.steps):
                row.update(evaluate(step))
                torch.save(dict(step=step,model=m.state_dict(),config=dict(sequence=128,rates=[1,2,4,8,16,32],group=a.group,reset_prob=a.reset_prob)),root/'save.tmp')
                (root/'save.tmp').replace(root/'latest.pt')
            with (root/'metrics.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
            print(round(time.monotonic()-tic,1),json.dumps(row))


if __name__ == '__main__':
    main()
