"""Dynamic-resolution image and video paths for the 10M codec."""
from torch import nn
import torch.nn.functional as F
import torch

from codec_rate_sweep import Lite
from wispell_video.continuous_codecs import LatentStats


class LiteVisualCodec(Lite):
    explicit_frames = True

    def __init__(self, rate):
        if rate not in (48, 96, 192):
            raise ValueError("Expected temporal stride 2 or 4 and spatial stride 16")
        super().__init__(rate)
        c = self.specs[rate][2]
        self.stats = LatentStats(c)
        self.still = nn.Conv2d(96,128,1)
        self.single = nn.Conv2d(128,96,1)
        self.photo_in = nn.Conv2d(224,c,1)
        self.photo_out = nn.Conv2d(c,224,1)

    def encode(self, x, state=None):
        n,f,_,h,w=x.shape
        if f not in (1,4):
            raise ValueError("Need single images or 4-frame video blocks")
        x=F.pad(x.flatten(0,1)-.5,(0,-w%16,0,-h%16),mode='replicate')
        x=self.stem(x.contiguous(memory_format=torch.channels_last))
        if f==4:
            x,state=self.temporal(x,state)
            x=self.pair(x.unflatten(0,(-1,2)).flatten(1,2))
        else:
            x,state=self.still(x),None
        x=self.head(self.enc_attn(self.encoder(x),2 if f==4 else 1))
        if f==4:
            z=self.compress(x.unflatten(0,(-1,2//self.t)).flatten(1,2))
        else:
            z=self.photo_in(x)
        return z.movedim(1,-1).unflatten(0,(n,-1)),state

    def decode(self, z, size, state=None, *, frames):
        # Still and 4x temporal latents share a one-plane shape. Pass modality explicitly.
        if frames not in (1,4) or z.shape[1]!=(self.t if frames==4 else 1):
            raise ValueError("Invalid codec format")
        x=z.flatten(0,1).movedim(-1,1)
        if frames==4:
            x=self.expand(x).unflatten(1,(2//self.t,224)).flatten(0,1)
        else:
            x=self.photo_out(x)
        x=self.decoder(self.dec_attn(x,2 if frames==4 else 1))
        if frames==4:
            x,state=self.smooth(self.split(x).unflatten(1,(2,96)).flatten(0,1),state)
        else:
            x,state=self.single(x),None
        y=self.rgb(x.contiguous(memory_format=torch.channels_last)).float()+.5
        return y.unflatten(0,(-1,frames))[...,:size[0],:size[1]],state

    def forward(self,x):
        z,_=self.encode(x)
        y,_=self.decode(z,x.shape[-2:],frames=x.size(1))
        return y,z
