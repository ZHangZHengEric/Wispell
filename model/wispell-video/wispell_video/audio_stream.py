"""One Wispell Audio stream per instance. Controls are Qwen text token IDs."""

import torch


class AudioStream:
    def __init__(self, model, codec, markers):
        self.model = model
        self.codec = codec
        self.markers = markers
        self.active = False
        self.reset()

    def reset(self):
        self.encoder_history = self.decoder_history = None
        self.encoder_state = self.decoder_state = None

    def control(self, token):
        if token not in (self.markers.start, self.markers.end):
            raise ValueError("expected music_start or music_end")
        self.reset()
        self.active = token == self.markers.start

    def check(self, token):
        if token != self.markers.frame or not self.active:
            raise ValueError("expected music_frame inside an open audio stream")

    @torch.no_grad()
    def encode(self, token, samples, k):
        self.check(token)
        if samples.shape != (1, 4000) or not 1 <= k <= self.model.slots:
            raise ValueError("expected one block and a valid prefix length")
        z, state = self.codec.encode(samples, self.encoder_state)
        z = self.codec.stats.normalize(z)
        e = self.model.encoder
        h = torch.cat([e.inp(z[:, 0]) + e.pos, e.queries], 1)
        h = e.blocks[0](h, e.mask)[:, None]
        mem = (
            h
            if self.encoder_history is None
            else torch.cat([self.encoder_history, h], 1)
        )
        h = self.model.enc_read(h, mem, z.new_zeros(mem.shape[:2], dtype=torch.long))[
            :, 0
        ]
        for layer in e.blocks[1:]:
            h = layer(h, e.mask)
        ids = e.fsq(e.out(h[:, 32:]))[0]
        self.encoder_history = mem[:, -self.model.history_blocks :]
        self.encoder_state = state
        return ids[:, :k]

    @torch.no_grad()
    def decode(self, token, ids, steps=8, noise=None):
        self.check(token)
        if ids.ndim != 2 or len(ids) != 1:
            raise ValueError("expected one prefix")
        if noise is None:
            noise = torch.randn(1, 32, 128, device=ids.device)
        z, hist = self.model.decode_block(ids, noise, steps, self.decoder_history)
        wav, state = self.codec.decode(
            self.codec.stats.restore(z[:, None]), self.decoder_state
        )
        self.decoder_history = hist
        self.decoder_state = state
        return wav
