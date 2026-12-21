"""Reset at sequence and row boundaries, independently of compute batch size."""
from pathlib import Path

import torch

from render_media_av import aligned_audio, read_video_window
from wispell_video.model import SAMPLES
from train_joint_velocity import patch_means


def video_batches(net, row, edge, batch, seed, device, *, sequence_length=None):
    path = Path(row["file"])
    start = row.get("start_block", 0)
    count = row.get("target_blocks", row["used_frames"] // 4 - start)
    length = count if sequence_length is None else sequence_length
    if batch < 1 or (sequence_length is not None and length < 1):
        raise ValueError("batch and sequence length must be positive")
    offset = 0
    while offset < count:
        position = offset % length
        if position == 0:
            cache = spatial = previous = None
        n = min(batch, count - offset, length - position)
        clip = read_video_window(
            path, start + offset, n, edge, include_previous=False
        ).to(device)
        if previous is not None:
            clip[0].copy_(previous)
        previous = clip[-1]
        wave, valid = (v.to(device) for v in aligned_audio(path, start + offset, n))
        with torch.autocast("cuda", torch.bfloat16):
            current = patch_means(clip[:-1])
            spatial = current if spatial is None else torch.cat((spatial, current))
            options = {}
            if hasattr(net, "trunk"):
                observed, modality = net.observed("video", clip, wave, valid)
                hidden, cache = net.trunk.forward_cached(
                    observed, modality, cache, position
                )
                options["block_condition"] = hidden
            rec, pred, snd = net(
                clip,
                wave,
                valid,
                seed + offset,
                sample=True,
                spatial_prefix=spatial,
                **options
            )
        yield clip[1:], wave, valid, rec, pred, snd
        offset += n


def music_batches(net, wave, batch, *, sequence_length=None):
    if batch < 1 or (sequence_length is not None and sequence_length < 1):
        raise ValueError("batch and sequence length must be positive")
    if sequence_length is not None:
        for seq in wave.split(sequence_length * SAMPLES, dim=1):
            yield from music_batches(net, seq, batch)
        return
    if not hasattr(net, "trunk"):
        yield wave, net.reconstruct_music(wave)[0]
        return
    cache = None
    offset = 0
    for chunk in wave.split(batch * SAMPLES, dim=1):
        observed, modality = net.observed("music", None, chunk, None)
        hidden, cache = net.trunk.forward_cached(observed, modality, cache, offset)
        yield chunk, net.reconstruct_music(chunk, block_condition=hidden)[0]
        offset += len(observed)
