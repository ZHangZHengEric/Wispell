"""Direct round trips only; render a fixed set of training sources."""
import argparse
from pathlib import Path
import random

import av
import numpy as np
import torch
from PIL import Image

from train_standalone_codec import build, chunks, load
from wispell_video.continuous_codecs import pack_visual, unpack_visual


def save_clip(path, frames):
    with av.open(str(path), 'w') as out:
        stream = out.add_stream('libx264', rate=24)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf':'14'}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


@torch.inference_mode()
def preview(kind, dest):
    ck = torch.load(Path(kind)/'baseline/checkpoint.pt', map_location='cpu', mmap=True, weights_only=True)
    a = argparse.Namespace(**ck['config'])
    model = build(kind)
    model.load_state_dict(ck['model'])
    model.eval().cuda()
    items = chunks(a)
    random.Random(a.seed).shuffle(items)
    print(kind, ck['step'], flush=True)
    if kind == 'visual':
        for tag in ('image', 'video'):
            index, item = next((j, it) for j, it in enumerate(items) if it[0] == tag and
                               (tag == 'image' or (it[2] >= 24 and it[3] == 2)))
            if tag == 'video':
                item = (*item[:2], item[2]-22, 24)
            _, rgb = load(a, item)
            x = rgb.cuda().movedim(-1, 2).float()/255
            enc = dec = None
            recon = []
            for part in x.split(1):
                z, enc = model.encode(part, enc)
                tok = pack_visual(model.stats.normalize(z))
                decoded = model.stats.restore(unpack_visual(tok, *z.shape[1:4]))
                y, dec = model.decode(decoded, x.shape[-2:], dec)
                recon.append(y.clamp(0,1))
            y = torch.cat(recon)
            print(tag, index, x.shape, tok.shape, 'PSNR', float(-10*(y-x).square().mean().log10()))
            both = torch.cat((x,y), -1).flatten(0,1).movedim(1,-1)
            frames = (both*255).round().byte().cpu().numpy()
            Image.fromarray(frames[-1]).save(dest/(tag+'.png'))
            if tag == 'video':
                save_clip(dest/'video.mp4', frames[:, :frames.shape[1]//2*2])
    else:
        import soundfile as sf
        for tag in ('piano','audio'):
            index, item = next((j, it) for j,it in enumerate(items) if it[0]==tag and
                               ((tag=='piano' and it[2]>=32) or (tag=='audio' and it[2]>=128000)))
            a.span = 48
            if tag == 'piano':
                item = (*item[:2], item[2]-32, 48)
            else:
                item = (*item[:2], item[2]-128000, item[3]+128000)
            _, x, valid = load(a, item)
            x = x.cuda()
            enc = dec = None
            recon = []
            for block in x.split(4000,-1):
                z, enc = model.encode(block, enc)
                tokens = model.stats.normalize(z).flatten(2)
                y, dec = model.decode(model.stats.restore(tokens.unflatten(-1,(32,128))), dec)
                recon.append(y)
            y = torch.cat(recon,-1)[valid]
            x = x[valid]
            print(tag,index, 'SNR',float(20*(x.norm()/(x-y).norm()).log10()),'ratio',float(y.norm()/x.norm()))
            for label, wave in [('source',x),('decoded',y)]:
                sf.write(dest/(tag+'-'+label+'.wav'),wave.cpu().numpy(),24000,subtype='PCM_16')


if __name__ == '__main__':
    dest = Path('preview')
    dest.mkdir(exist_ok=True)
    for kind in ('visual','audio'):
        preview(kind, dest)
