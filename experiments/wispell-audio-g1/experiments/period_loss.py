import torch

def multiscale_period(pred, target):
    # 24 kHz, windows of 20/40/80/160 ms. No wrap-around at the edges.
    x = torch.cat([pred, target], 0).float()
    values = []
    for size in (480, 960, 1920, 3840):
        frames = x.unfold(-1, size, size//2)
        if (x.shape[-1] - size) % (size//2):
            frames = torch.cat((frames,x[:,None,-size:]),dim=1)
        frames = frames-frames.mean(-1,keepdim=True)
        nfft = 1 << (2*size-2).bit_length()
        fft = torch.fft.rfft(frames,n=nfft)
        # Lag 12..min(400,size/2), roughly 60-2000 Hz.
        stop=min(400,size//2)
        ac = torch.fft.irfft(fft.real.square()+fft.imag.square(), n=nfft)[...,12:stop+1]
        sq=frames.square().cumsum(-1)
        left=sq[...,size-stop-1:size-12].flip(-1)
        right=sq[..., -1:]-sq[...,11:stop]
        floor=size*(0.002**2)
        ac=ac/((left+floor)*(right.clamp_min(0)+floor)).sqrt()
        a,b=ac.chunk(2)
        power=sq.chunk(2)[1][...,-1:]
        weight=(power/(power+floor))*(.25+.75*b.abs().amax(-1,keepdim=True))
        values.append((weight*((a-b).square()+1e-6).sqrt().sub(.001)).mean((1,2)))
    return torch.stack(values,-1)

def period_positions(valid, step, rank):
    # Independent RNG to preserve the original sampling stream.
    gen=torch.Generator(device=valid.device).manual_seed(638419+step*37+rank)
    draw=torch.rand(valid.shape,device=valid.device,generator=gen)
    return draw.masked_fill(~valid,-1.).topk(min(4,valid.shape[1]),dim=1).indices
