"""Observed single-image and waveform reconstruction. Neither route uses the time trunk."""

import torch
from torch import nn
from torch.nn import functional as F

from region_codec import SHAPE
from train_joint_velocity import JointModel
from wispell_video.model import AudioCodec, Config, SAMPLES, audio_projection
from wispell_video.picture_loss import ms_sttd_image, joint_picture_loss
from wispell_video.training import spectral_loss


class SharedVisualReconstructor(JointModel):
    """Use the video weights for one output frame and optional reference images."""

    def encode_image_condition(self, pixels):
        batch = len(pixels)
        # Reuse the regional encoder's static appearance inputs and full-frame box.
        appearance = F.interpolate(
            pixels.permute(0, 3, 1, 2).float() / 255,
            SHAPE,
            mode="bilinear",
            align_corners=False,
        ).repeat(1, 4, 1, 1)
        features = self.condition.encoder(
            torch.zeros_like(appearance), appearance
        ).flatten(1)
        box = features.new_tensor([0, 0, 1, 1, 0, 0, 0, 0]).expand(batch, -1)
        return self.condition.norm(torch.cat((box, features), 1))

    def image_conditions(self, condition, height, width, references):
        grids = []
        for image in references:
            if (
                image.ndim != 4
                or image.shape[0] != len(condition)
                or image.shape[-1] != 3
            ):
                raise ValueError("references must be ordered batches of RGB images")
            grids.append(self.encode(image[:, None]))
        return self.head.prepare_image(condition, height, width, grids)

    def sample_image(self, condition, height, width, *, references=(), generator=None):
        """Decode an externally supplied block condition; only references are encoded."""
        if min(height, width) < 1:
            raise ValueError("invalid output size")
        h, w = max(2, (height + 15) // 16), max(2, (width + 15) // 16)
        prepared = self.image_conditions(condition, h, w, references)
        noise = (
            torch.randn(
                (len(condition), h, w, 256),
                device=condition.device,
                generator=generator,
            )
            * self.noise_std
        )
        final = self.sample_grid(prepared, noise)
        return self.decode(final, height, width)

    def encode_target_grid(self, pixels):
        _, height, width, _ = pixels.shape
        extended = F.pad(
            pixels.permute(0, 3, 1, 2),
            (0, max(0, 32 - width), 0, max(0, 32 - height)),
            mode="replicate",
        )
        return self.encode(extended.permute(0, 2, 3, 1)[:, None])

    def reconstruct_image(
        self,
        pixels,
        *,
        sample=False,
        generator=None,
        supervise_codec=False,
        codec_indices=None,
        references=(),
        block_condition=None,
    ):
        batch, height, width, _ = pixels.shape
        z = self.encode_target_grid(pixels)
        condition = self.encode_image_condition(pixels) if block_condition is None else block_condition
        if sample:
            return self.decode(z, height, width), self.sample_image(
                condition, height, width, references=references, generator=generator
            )
        prepared = self.image_conditions(condition, *z.shape[1:3], references)
        noise = torch.randn(z.shape, device=z.device, generator=generator) * self.noise_std
        t = torch.rand(batch, device=z.device, generator=generator)
        if hasattr(self.head, "endpoint_loss"):
            error, endpoint = self.head.endpoint_loss(
                prepared, noise, t, z, self.flow_time_counts, self.train_one_jump
            )
            loss = error.mean()
        elif self.train_one_jump:
            error, endpoint = self.one_jump_loss(prepared, noise, t, z)
            loss = error.mean()
        else:
            time = t[:, None, None, None]
            state = torch.lerp(noise, z.float(), time)
            velocity = self.head(prepared, state, t, noise)
            loss = F.mse_loss(velocity.float(), z.detach().float() - noise)
            endpoint = state + (1 - time) * velocity
        pred = self.decode(endpoint, height, width)
        if supervise_codec:
            direct_grid = z if codec_indices is None else z[codec_indices]
            return loss, pred, self.decode(direct_grid, height, width)
        return loss, pred


class ImageReconstructor(SharedVisualReconstructor):
    forward = SharedVisualReconstructor.reconstruct_image


def image_picture_objective(pred, target, metric):
    distortion = ms_sttd_image(pred - target)
    # SqueezeNet needs a minimum spatial extent; only its inputs are padded.
    pad = (0, max(0, 64 - target.size(-1)), 0, max(0, 64 - target.size(-2)))
    perceptual = metric(
        F.pad(pred.clamp(0, 1), pad, mode="replicate"),
        F.pad(target, pad, mode="replicate"),
        normalize=True,
    ).mean()
    return joint_picture_loss(distortion, perceptual), dict(
        ms_sttd=distortion, lpips=perceptual
    )


def image_objective(pred, target, flow_mse, metric):
    picture, terms = image_picture_objective(pred, target, metric)
    return flow_mse + picture, {"velocity_mse": flow_mse, **terms}


class AudioReconstructor(nn.Module):
    """One set of weights for music files and video audio, continuous across blocks."""

    def __init__(self, config=None):
        super().__init__()
        cfg = config or Config.flow_video()
        self.codec = AudioCodec(cfg)
        self.condition = nn.Sequential(
            nn.Linear(2 * cfg.latent, cfg.width), nn.LayerNorm(cfg.width)
        )
        self.audio = audio_projection(cfg)
        self.logits = nn.Linear(cfg.width, cfg.components)
        self.components = cfg.components
        self.latent = cfg.latent

    def encode_condition(self, wave, state=None):
        if wave.ndim != 2 or not wave.size(1) or wave.size(1) % SAMPLES:
            raise ValueError("expected whole 4000-sample audio blocks")
        batch = wave.size(0)
        z, enc_state = self.codec.encode(wave, state)
        hidden = self.condition(z.reshape(batch, -1, 2 * self.latent))
        return hidden, enc_state

    def decode_condition(self, hidden, state=None):
        batch = hidden.size(0)
        params = self.audio(hidden).reshape(
            batch, -1, self.components, 2, 2, self.latent
        )
        means = params[:, :, :, 0]
        weights = self.logits(hidden).softmax(-1)[..., None, None]
        estimate = (weights * means).sum(2).reshape(batch, -1, self.latent)
        return self.codec.decode(estimate, state)

    def encode_blocks(self, wave):
        return self.encode_condition(wave)[0]

    def decode_blocks(self, condition):
        return self.decode_condition(condition)[0]

    def forward(self, wave, state=(None, None)):
        hidden, enc_state = self.encode_condition(wave, state[0])
        decoded, dec_state = self.decode_condition(hidden, state[1])
        return decoded, (enc_state, dec_state)


class DirectAudioCodec(nn.Module):
    """Ablation for training the original codec directly with waveform supervision."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(self, wave):
        features, enc_state = self.codec.encode(wave, None)
        audio, dec_state = self.codec.decode(features, None)
        return audio, (enc_state, dec_state)


class PatchAudioReconstructor(nn.Module):
    """Continuous waveform codec. A 4000-sample block has 32 ordered 64-D slots."""

    def __init__(self, audio_dims=2048):
        super().__init__()
        if audio_dims not in (2048, 256):
            raise ValueError("supported audio widths are 2048 and 256")
        self.audio_dims = audio_dims
        self.analysis = nn.Linear(125, 64, bias=False)
        self.synthesis = nn.Linear(64, 125, bias=False)
        self.reduce = (
            nn.Linear(64, 8, bias=False) if audio_dims == 256 else nn.Identity()
        )
        self.expand = (
            nn.Linear(8, 64, bias=False) if audio_dims == 256 else nn.Identity()
        )

    def encode_condition(self, wave):
        if wave.ndim != 2 or not wave.size(1) or wave.size(1) % SAMPLES:
            raise ValueError("expected complete audio blocks")
        slots = self.reduce(self.analysis(wave.unflatten(-1, (-1, 125))))
        return slots.reshape(wave.size(0), -1, self.audio_dims)

    def decode_condition(self, condition):
        if condition.ndim != 3 or condition.size(-1) != self.audio_dims:
            raise ValueError("unexpected audio block width")
        slots = condition.reshape(condition.size(0), -1, self.audio_dims // 32)
        return self.synthesis(self.expand(slots)).flatten(1)

    encode_blocks = encode_condition
    decode_blocks = decode_condition

    def forward(self, wave):
        return self.decode_condition(self.encode_condition(wave)), (None, None)


def make_audio(architecture):
    if architecture == "legacy":
        return AudioReconstructor()
    if architecture == "codec-only":
        return DirectAudioCodec(AudioCodec(Config.flow_video()))
    if architecture in ("patch", "patch256"):
        return PatchAudioReconstructor(256 if architecture == "patch256" else 2048)
    raise ValueError(f"unknown audio architecture: {architecture}")


def audio_state(state):
    if any(key.startswith("sound.") for key in state):
        return {k[6:]: v for k, v in state.items() if k.startswith("sound.")}
    return state


def audio_architecture_from_state(state):
    state = audio_state(state)
    if "reduce.weight" in state:
        return "patch256"
    if "analysis.weight" in state and "synthesis.weight" in state:
        return "patch"
    if "condition.0.weight" in state:
        return "legacy"
    if any(k.startswith("codec.") for k in state):
        return "codec-only"
    raise ValueError("checkpoint contains no recognized audio branch")


def audio_objective(pred, target):
    waveform = F.l1_loss(pred, target)
    spectrum = spectral_loss(pred, target, torch.ones_like(target, dtype=torch.bool))
    return waveform + 0.1 * spectrum, dict(waveform_l1=waveform, spectral=spectrum)


class DenseAVFusion(nn.Module):
    """Encode two observations in one shared vector and read each modality from it."""

    def __init__(self, width=2048):
        super().__init__()
        self.encode = nn.Linear(width * 2, width, bias=False)
        self.picture = nn.Linear(width, width, bias=False)
        self.sound = nn.Linear(width, width, bias=False)
        # Start both readers on the coordinates of the pretrained codecs.
        # The visual condition is normalized while audio carries waveform amplitude.
        with torch.no_grad():
            eye = torch.eye(width)
            self.encode.weight.copy_(torch.cat((eye, 8 * eye), dim=1))
            self.picture.weight.copy_(eye)
            self.sound.weight.copy_(eye / 8)

    def forward(self, visual, audio):
        shared = self.encode(torch.cat((visual, audio), dim=-1))
        return self.picture(shared), self.sound(shared)


class JointAVReconstructor(nn.Module):
    """One shared 2048-vector per synchronized block, with modality-specific readers."""

    def __init__(self, audio_architecture="patch", fusion=None):
        super().__init__()
        self.visual = SharedVisualReconstructor()
        self.sound = make_audio(audio_architecture)
        if fusion is None:
            fusion = "dense" if audio_architecture == "patch" else "add"
        if fusion not in ("add", "dense") or (
            fusion == "dense" and audio_architecture != "patch"
        ):
            raise ValueError(
                "dense AV fusion requires the standard 32 x 64 audio codec"
            )
        self.fusion = DenseAVFusion() if fusion == "dense" else None

    def reconstruct_image(self, x, **kwargs):
        return self.visual.reconstruct_image(x, **kwargs)

    def reconstruct_music(self, wave):
        return self.sound(wave)

    @staticmethod
    def visual_history(previous, spatial_prefix):
        from train_joint_velocity import patch_means

        if spatial_prefix is None:
            return patch_means(previous)[:-1], 0
        # Prefix contains coarse versions of all fine predecessors through this batch.
        return spatial_prefix[:-1], len(spatial_prefix) - len(previous)

    def forward(self, clip, waveform, valid, seed, *, sample=False, spatial_prefix=None):

        previous, current = clip[:-1], clip[1:]
        visual = self.visual.condition(previous, current)
        hidden = visual
        sound = None
        if valid.any():
            audio = self.sound.encode_blocks(waveform.masked_fill(~valid, 0))[0]
            has_audio = valid.reshape(len(current), SAMPLES).any(-1, keepdim=True)
            if self.fusion is not None:
                picture_condition, sound_condition = self.fusion(visual, audio)
                hidden = torch.where(has_audio, picture_condition, visual)
            elif audio.size(-1) == 256:
                joint = torch.cat((visual[:, :1792], audio), dim=-1)
                hidden = torch.where(has_audio, joint, visual)
                sound_condition = hidden[:, 1792:]
            else:
                joint = F.layer_norm(visual + audio, (2048,))
                hidden = torch.where(has_audio, joint, visual)
                sound_condition = hidden
            sound = self.sound.decode_blocks(sound_condition.unsqueeze(0))
        history, offset = self.visual_history(previous, spatial_prefix)
        result = self.visual(
            previous,
            current,
            history,
            offset,
            seed,
            sample=sample,
            block_condition=hidden,
        )
        return result[0], result[1], sound


def masked_audio_objective(pred, target, valid):
    """Waveform over observed samples; each STFT term over fully observed windows."""
    if not valid.any():
        raise ValueError("audio objective requires observed samples")
    if valid.all():
        return audio_objective(pred, target)
    waveform = (pred[valid] - target[valid]).abs().mean()
    spectral = []
    for size in (256, 512, 1024):
        hop = size // 4
        support = F.pad(
            valid.float().unsqueeze(1), (size // 2, size // 2), mode="reflect"
        )
        keep = support.squeeze(1).unfold(-1, size, hop).amin(-1).bool()
        if keep.any():
            window = torch.hann_window(size, device=pred.device)

            def view(wave):
                spec = torch.stft(
                    wave.float(), size, hop, window=window, return_complex=True
                )
                return spec.abs().log1p().transpose(1, 2)[keep]

            spectral.append((view(pred) - view(target)).abs().mean())
    spectrum = torch.stack(spectral).mean() if spectral else waveform.new_zeros(())
    return waveform + 0.1 * spectrum, dict(waveform_l1=waveform, spectral=spectrum)
