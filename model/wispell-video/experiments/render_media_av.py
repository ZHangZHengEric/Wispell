"""Render a joint AV checkpoint or legacy independent branches on one 24 Hz clock."""

import argparse
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
import torch
from pretrain_visual import read_frames
from train_joint_velocity import JointModel, patch_means
from still_and_sound import (
    make_audio,
    audio_architecture_from_state,
    audio_state,
    JointAVReconstructor,
)
from wispell_video.model import FPS, FRAMES, SAMPLES, SAMPLE_RATE


def aligned_audio(path, start_block, blocks):
    # Both timestamps are expressed on the container clock, including stream offsets.
    with av.open(str(path)) as c:
        video = c.streams.video[0]
        origin = (video.start_time or 0) * video.time_base
        first = round(origin * SAMPLE_RATE) + start_block * SAMPLES
        count = blocks * SAMPLES
        samples = np.zeros(count, np.float32)
        valid = np.zeros(count, bool)
        if not c.streams.audio:
            return torch.from_numpy(samples)[None], torch.from_numpy(valid)[None]
        stream = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        next_sample = None

        def copy(frame):
            nonlocal next_sample
            if frame.pts is None:
                raise ValueError("missing audio timestamp")
            pos = round(frame.pts * frame.time_base * SAMPLE_RATE) - first
            # Some AAC tracks round packet timestamps to milliseconds. Keep the
            # continuous sample clock there; preserve actual stream offsets and gaps.
            if (
                next_sample is not None
                and abs(pos - next_sample) <= SAMPLE_RATE // 1000
            ):
                pos = next_sample
            next_sample = pos + frame.samples
            lo, hi = max(0, pos), min(count, pos + frame.samples)
            if lo < hi:
                samples[lo:hi] = frame.to_ndarray()[0, lo - pos : hi - pos]
                valid[lo:hi] = True
            return pos >= count

        for frame in c.decode(stream):
            if any(copy(item) for item in resampler.resample(frame)):
                break
        else:
            for item in resampler.resample(None):
                copy(item)
    return torch.from_numpy(samples)[None], torch.from_numpy(valid)[None]


def mux(path, frames, samples):
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=FPS)
        v.height, v.width = frames.shape[1:3]
        v.pix_fmt = "yuv420p" if v.height % 2 == 0 and v.width % 2 == 0 else "yuv444p"
        a = c.add_stream("aac", rate=SAMPLE_RATE) if samples is not None else None
        if a is not None:
            a.layout = "mono"
        for i, rgb in enumerate(frames):
            f = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            f.pts, f.time_base = i, Fraction(1, FPS)
            for packet in v.encode(f):
                c.mux(packet)
            if a is None:
                continue
            lo, hi = i * SAMPLE_RATE // FPS, (i + 1) * SAMPLE_RATE // FPS
            af = av.AudioFrame.from_ndarray(
                samples[:, lo:hi].copy(), format="fltp", layout="mono"
            )
            af.pts, af.time_base, af.sample_rate = (
                lo,
                Fraction(1, SAMPLE_RATE),
                SAMPLE_RATE,
            )
            for packet in a.encode(af):
                c.mux(packet)
        for stream in (v, a) if a is not None else (v,):
            for packet in stream.encode():
                c.mux(packet)


def read_video_window(path, start, blocks, edge, *, include_previous=False):
    """Standalone clips may request a predecessor. Packed inputs supply their own."""
    before = int(include_previous and start > 0)
    frames = read_frames(
        path,
        (start - before) * FRAMES,
        (blocks + before) * FRAMES,
        native=True,
        max_edge=edge,
    )
    clip = torch.from_numpy(frames).unflatten(0, (-1, FRAMES))
    return clip if before else torch.cat((torch.zeros_like(clip[:1]), clip))


@torch.inference_mode()
def render(a):
    if a.start < 0 or a.blocks < 1:
        raise ValueError("expected a non-negative start and a positive block count")
    device = torch.device(a.device)
    torch.set_num_threads(2)
    if a.checkpoint:
        saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = saved["model"]
        config = saved.get("config", {})
        if config.get("structured_media"):
            from structured_media import from_config
            net = from_config(config)
        elif config.get("time_trunk"):
            from temporal_media import TemporalAVReconstructor
            net = TemporalAVReconstructor(
                config.get("trunk_residual_scale"),
                attention_residuals=config.get("attention_residuals",False),
            )
        else:
            net = JointAVReconstructor(
                audio_architecture_from_state(state),
                "dense" if "fusion.encode.weight" in state else "add",
            )
        net.to(device).eval()
        net.load_state_dict(state)
    else:
        if not a.visual_checkpoint or not a.audio_checkpoint:
            raise ValueError("provide a joint checkpoint or both branch weights")
        vis = JointModel().to(device).eval()
        visstate = torch.load(
            a.visual_checkpoint, map_location="cpu", weights_only=True, mmap=True
        )["model"]
        if "visual.analysis" in visstate:
            visstate = {
                k[7:]: v for k, v in visstate.items() if k.startswith("visual.")
            }
        vis.load_state_dict(visstate)
        audstate = audio_state(
            torch.load(
                a.audio_checkpoint, map_location="cpu", weights_only=True, mmap=True
            )["model"]
        )
        aud = make_audio(audio_architecture_from_state(audstate)).to(device).eval()
        aud.load_state_dict(audstate)
    clip = read_video_window(a.video, a.start, a.blocks, a.edge)
    waveform, valid = aligned_audio(a.video, a.start, a.blocks)
    waveform = waveform.to(device)
    if a.checkpoint:
        with torch.autocast(device.type, torch.bfloat16):
            _, estimate, sound = net(
                clip.to(device), waveform, valid.to(device), 1981, sample=True
            )
        images = [
            estimate.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu()
        ]
    else:
        with torch.autocast(device.type, torch.bfloat16):
            coarse = torch.cat([patch_means(c.to(device)) for c in clip[:-1].split(1)])
            images = []
            for i in range(a.blocks):
                _, pred = vis(
                    clip[i : i + 1].to(device),
                    clip[i + 1 : i + 2].to(device),
                    coarse[:i],
                    i,
                    1981 + i,
                    sample=True,
                )
                images.append(
                    pred.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu()
                )
        sound, _ = aud(waveform)
    a.out.mkdir(parents=True, exist_ok=True)
    mux(
        a.out / "original.mp4",
        clip[1:].flatten(0, 1).numpy(),
        waveform.cpu().numpy() if valid.any() else None,
    )
    mux(
        a.out / "reconstruction.mp4",
        torch.cat(images).numpy(),
        sound.float().cpu().masked_fill(~valid, 0).numpy() if valid.any() else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="joint audio/vision checkpoint")
    p.add_argument("--visual-checkpoint", type=Path)
    p.add_argument("--audio-checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--edge", type=int, default=512)
    p.add_argument("--device", default="cuda")
    render(p.parse_args())
