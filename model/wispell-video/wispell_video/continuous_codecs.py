"""Continuous 4096-wide media tokens. State belongs to one recording only."""
import torch
from torch import nn
from torch.nn import functional as F


class LatentStats(nn.Module):
    """Channel statistics are buffers. Encode/decode train in native units."""
    def __init__(self, channels):
        super().__init__()
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("second", torch.ones(channels))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def observe(self, z):
        if not self.training or not z.numel():
            return
        z = z.detach().float().reshape(-1, self.mean.numel())
        self.updates.add_(1)
        w = self.updates.float().clamp(max=100).reciprocal()
        self.mean.lerp_(z.mean(0), w)
        self.second.lerp_(z.square().mean(0), w)

    def std(self):
        return (self.second - self.mean.square()).clamp_min(1e-8).sqrt()

    def normalize(self, z):
        return (z.float() - self.mean) / self.std()

    def restore(self, z):
        return z.float() * self.std() + self.mean


def pack_visual(z):
    """[blocks,1|2,h,w,32] -> [blocks,tiles,4096]. Pad edges and odd image tiles."""
    n, t, h, w, c = z.shape
    if t not in (1, 2) or c != 32:
        raise ValueError("expected image or two temporal planes")
    z = F.pad(z, (0, 0, 0, -w % 8, 0, -h % 8))
    tiles = z.reshape(n, t, (h+7)//8, 8, (w+7)//8, 8, c)
    flat = tiles.permute(0, 2, 4, 1, 3, 5, 6).reshape(n, -1)
    return F.pad(flat, (0, -flat.size(1) % 4096)).reshape(n, -1, 4096)


def unpack_visual(tokens, t, h, w):
    a, b = (h+7)//8, (w+7)//8
    z = tokens.flatten(1)[:, :a*b*t*2048].reshape(len(tokens), a, b, t, 8, 8, 32)
    return z.permute(0, 3, 1, 4, 2, 5, 6).reshape(len(tokens), t, a*8, b*8, 32)[:, :, :h, :w]


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
                                 nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


def down(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), Residual(b), Residual(b))


def up(a, b):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         nn.Conv2d(a, b, 3, padding=1), Residual(b), Residual(b))


class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d*3)
        self.out = nn.Linear(d, d)

    def forward(self, x, causal=False):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, 8, -1)).unbind(-3)
        y = F.scaled_dot_product_attention(*(u.transpose(1, 2) for u in (q, k, v)),
                                           is_causal=causal)
        return x + self.out(y.transpose(1, 2).flatten(2))


class Axial(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial, self.time = Attn(512), Attn(512)

    def forward(self, x, t):
        n, c, h, w = x.shape
        y = self.spatial(x.flatten(2).transpose(1, 2))
        if t > 1:
            y = y.reshape(n//t, t, h*w, c).transpose(1, 2)
            y = self.time(y.reshape(-1, t, c)).reshape(n//t, h*w, t, c)
            y = y.transpose(1, 2).reshape(n, h*w, c)
        return y.transpose(1, 2).reshape(n, c, h, w)


class Temporal(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mix = nn.Conv3d(c, c, (3, 1, 1), groups=c)

    def forward(self, x, state):
        # Frames of one recording. Return the last two features for the next call.
        prior = x[:1].expand(2, -1, -1, -1) if state is None else state
        u = torch.cat((prior, x))
        return x + self.mix(u.transpose(0, 1)[None])[0].transpose(0, 1), u[-2:].detach().clone()


class BalancedVisualCodec(nn.Module):
    """Input [blocks,4,3,H,W] or independent [images,1,3,H,W], RGB in [0,1]."""
    def __init__(self):
        super().__init__()
        self.stats = LatentStats(32)
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), Residual(64),
                                  down(64, 128), down(128, 192))
        self.temporal = Temporal(192)
        self.pair = nn.Conv2d(384, 256, 1)
        self.still = nn.Conv2d(192, 256, 1)
        self.encoder = nn.Sequential(down(256, 384), down(384, 512))
        self.enc_attn = Axial()
        self.head = nn.Sequential(Residual(512), Residual(512), nn.GroupNorm(32, 512),
                                  nn.SiLU(), nn.Conv2d(512, 32, 3, padding=1))
        self.start = nn.Conv2d(32, 512, 3, padding=1)
        self.dec_attn = Axial()
        self.decoder = nn.Sequential(Residual(512), Residual(512), up(512, 384), up(384, 256))
        self.split = nn.Conv2d(256, 384, 1)
        self.single = nn.Conv2d(256, 192, 1)
        self.smooth = Temporal(192)
        self.rgb = nn.Sequential(up(192, 128), up(128, 64), Residual(64),
                                 nn.GroupNorm(32, 64), nn.SiLU(), nn.Conv2d(64, 3, 3, padding=1))

    def encode(self, rgb, state=None):
        n, f, _, h, w = rgb.shape
        if f not in (1, 4):
            raise ValueError("expected 1 or 4 frames")
        x = F.pad(rgb.flatten(0, 1) - .5, (0, -w % 16, 0, -h % 16), mode="replicate")
        x = self.stem(x.contiguous(memory_format=torch.channels_last))
        if f == 4:
            x, state = self.temporal(x, state)
            x = self.pair(x.unflatten(0, (-1, 2)).flatten(1, 2))
        else:
            x, state = self.still(x), None
        x = self.head(self.enc_attn(self.encoder(x), 2 if f == 4 else 1))
        return x.movedim(1, -1).unflatten(0, (n, -1)), state

    def decode(self, z, size, state=None):
        n, t = z.shape[:2]
        x = self.start(z.flatten(0, 1).movedim(-1, 1))
        x = self.decoder(self.dec_attn(x, t))
        if t == 2:
            x = self.split(x).unflatten(1, (2, 192)).flatten(0, 1)
            x, state = self.smooth(x, state)
        else:
            x, state = self.single(x), None
        y = self.rgb(x.contiguous(memory_format=torch.channels_last)).float() + .5
        return y.unflatten(0, (n, -1))[..., :size[0], :size[1]], state


class Causal(nn.Conv1d):
    def forward(self, x, memory):
        past = (self.kernel_size[0]-1)*self.dilation[0]+1-self.stride[0]
        left = memory.get(self.key)
        if left is None:
            left = x.new_zeros(x.size(0), x.size(1), past)
        seq = torch.cat((left, x), -1)
        memory[self.key] = seq[..., -past:].detach().clone()
        return super().forward(seq)


class AudioRes(nn.Module):
    def __init__(self, d, dilation):
        super().__init__()
        self.conv = Causal(d, d//2, 3, dilation=dilation)
        self.mix = nn.Conv1d(d//2, d, 1)

    def forward(self, x, memory):
        return x + self.mix(F.silu(self.conv(F.silu(x), memory)))


class AudioStage(nn.Module):
    def __init__(self, a, b, upsample=False):
        super().__init__()
        self.res = nn.ModuleList(AudioRes(a, d) for d in (1, 3))
        self.up = upsample
        self.change = Causal(a, b*5, 3) if self.up else Causal(a, b, 10, stride=5)

    def forward(self, x, memory):
        for r in self.res:
            x = r(x, memory)
        y = self.change(x, memory)
        if self.up:
            y = y.unflatten(1, (-1, 5)).transpose(-1, -2).flatten(2)
        return y


class ContinuousAudioCodec(nn.Module):
    """24 kHz mono. A 4000 sample block occupies exactly one 4096-wide position."""
    def __init__(self):
        super().__init__()
        self.stats = LatentStats(128)
        self.first = Causal(1, 64, 7)
        self.down = nn.ModuleList([AudioStage(64, 128), AudioStage(128, 256), AudioStage(256, 384)])
        self.enc, self.dec = Attn(384), Attn(384)
        self.project = nn.Linear(384, 128)
        self.expand = nn.Linear(128, 384)
        self.up = nn.ModuleList([AudioStage(384, 256, True), AudioStage(256, 128, True),
                                 AudioStage(128, 64, True)])
        self.last = Causal(64, 1, 7)
        for key, module in self.named_modules():
            if isinstance(module, Causal):
                module.key = key

    def encode(self, wave, state=None):
        memory = {} if state is None else state.copy()
        b = len(wave)
        x = self.first(wave.reshape(b, 1, -1), memory)
        for stage in self.down:
            x = stage(x, memory)
        x = x.transpose(1, 2).reshape(-1, 32, 384)
        z = self.project(self.enc(x, causal=True))
        return z.reshape(b, -1, 32, 128), memory

    def decode(self, z, state=None):
        memory = {} if state is None else state.copy()
        b = len(z)
        x = self.dec(self.expand(z.reshape(-1, 32, 128)), causal=True)
        x = x.reshape(b, -1, 384).transpose(1, 2)
        for stage in self.up:
            x = stage(x, memory)
        return self.last(x, memory).float().squeeze(1), memory
