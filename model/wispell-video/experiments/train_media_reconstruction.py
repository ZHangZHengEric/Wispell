"""Independent image/music/video-audio reconstruction pilots. No time trunk."""

import argparse
from copy import copy
import hashlib
import json
import math
import os
import random
import sys
import wave
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from lpips import LPIPS

from render_media_av import aligned_audio, mux, read_video_window
from train_joint_velocity import rgb
from wispell_video.picture_loss import ms_sttd_chunk, joint_picture_loss
from still_and_sound import (
    JointAVReconstructor,
    masked_audio_objective,
    ImageReconstructor,
    make_audio,
    audio_state,
    audio_architecture_from_state,
    image_objective,
    image_picture_objective,
    audio_objective,
)
from wispell_video.model import SAMPLE_RATE, SAMPLES, FRAMES, FPS
from train_velocity_picture import atomic_save


@lru_cache(maxsize=int(os.environ.get("WISPELL_AUDIO_CACHE_FILES", "3")))
def read_audio(path):
    # Retain real audio frames. Resampling happens on read, never in a second PCM cache on disk.
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError(f"missing audio track: {path}")
        stream = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in c.decode(stream):
            chunks.extend(f.to_ndarray()[0] for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray()[0] for f in resampler.resample(None))
    if not chunks:
        raise ValueError(f"empty audio track: {path}")
    return torch.from_numpy(np.concatenate(chunks))


def media_kind(path):
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        return "image"
    if suffix in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff"}:
        return "music"
    with av.open(str(path)) as container:
        if container.streams.video:
            return "video"
        if container.streams.audio:
            return "music"
    raise ValueError(f"no supported media stream in {path}")


def example(kind, path, rng, edge, blocks, device):
    if kind == "image":
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.array(im)).unsqueeze(0).to(device)
    audio = read_audio(path)
    count = min(blocks, len(audio) // SAMPLES)
    if count < 1:
        raise ValueError(f"no complete audio block: {path}")
    start = rng.randrange(len(audio) // SAMPLES - count + 1) * SAMPLES
    return audio[start : start + count * SAMPLES].unsqueeze(0).to(device)


def image_references(a, row, device):
    paths = row.get("references", [])
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError("references must be an ordered list of source image paths")
    return tuple(
        example("image", a.manifest.parent / path, None, a.edge, 1, device)
        for path in paths
    )


def save_wave(path, x):
    samples = (
        (x.detach().flatten().cpu().clamp(-1, 1) * 32767)
        .round()
        .to(torch.int16)
        .numpy()
    )
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        f.writeframes(samples.astype("<i2", copy=False).tobytes())


def save_rgb(path, x):
    data = (
        x.detach().clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    )
    Image.fromarray(data).save(path)


def video_example(a, row, seed):
    path = a.manifest.parent / row["file"]
    frames = row.get("used_frames")
    if frames is None:
        if "source_seconds" in row:
            frames = int(row["source_seconds"] * FPS)
        else:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                duration = (
                    stream.duration * stream.time_base
                    if stream.duration is not None
                    else container.duration / av.time_base
                )
                frames = int(duration * FPS)
    available = frames // FRAMES
    if available < 1:
        raise ValueError(f"{path} has no complete video block")
    count = min(a.blocks, available)
    start = random.Random(seed).randint(0, available - count)
    clip = read_video_window(path, start, count, a.edge, include_previous=False).to(a.device)
    wave, valid = aligned_audio(path, start, count)
    return clip, wave.to(a.device), valid.to(a.device)


def video_step(net, a, row, seed, metric):
    clip, wave, valid = video_example(a, row, seed)
    with torch.autocast(clip.device.type, torch.bfloat16):
        flow, pred, sound = net(clip, wave, valid, seed)
    target = rgb(clip[1:])
    residual = pred.float() - target
    distortion = ms_sttd_chunk(residual, len(target), len(target) - 1)
    pad = (0, max(0, 64 - target.shape[-1]), 0, max(0, 64 - target.shape[-2]))
    lp = metric(
        F.pad(pred.float().clamp(0, 1), pad, mode="replicate"),
        F.pad(target, pad, mode="replicate"),
        normalize=True,
    ).mean()
    loss = flow + joint_picture_loss(distortion, lp)
    terms = dict(
        velocity_mse=flow, ms_sttd=distortion, lpips=lp, valid_audio_samples=valid.sum()
    )
    if sound is not None:
        audio, parts = masked_audio_objective(sound.float(), wave, valid)
        loss = loss + a.audio_weight * audio
        terms.update(audio_loss=audio, **parts)
    return loss, terms


@torch.no_grad()
def evaluate_video(net, a, rows, step):
    net.eval()
    scores = {}
    for part in ("train", "validation"):
        if not rows[part]:
            continue
        error = power = audio_error = 0.0
        pixels = valid_samples = 0
        for i, row in enumerate(rows[part][: a.eval_items]):
            clip, wave, valid = video_example(a, row, 73 + i)
            with torch.autocast(clip.device.type, torch.bfloat16):
                _, pred, sound = net(clip, wave, valid, 73 + i, sample=True)
            gt = rgb(clip[1:])
            error += (pred.float() - gt).square().sum().item()
            pixels += gt.numel()
            if sound is not None:
                audio_error += (
                    (sound.float()[valid] - wave[valid]).square().sum().item()
                )
                power += wave[valid].square().sum().item()
                valid_samples += valid.sum().item()
            if i == 0:
                for name, frames, audio in (
                    ("original", gt, wave),
                    ("recon", pred, sound),
                ):
                    data = (
                        frames.clamp(0, 1)
                        .mul(255)
                        .round()
                        .byte()
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                    )
                    track = (
                        audio.float().masked_fill(~valid, 0).cpu().numpy()
                        if sound is not None
                        else None
                    )
                    mux(a.out / f"{part}-{step:06d}-{name}.mp4", data, track)
        scores[f"{part}/psnr"] = 10 * math.log10(pixels / max(error, 1e-12))
        scores[f"{part}/valid_audio_samples"] = valid_samples
        if valid_samples:
            scores[f"{part}/waveform_snr_db"] = 10 * math.log10(
                max(power, 1e-12) / max(audio_error, 1e-12)
            )
    net.train()
    return scores


@torch.no_grad()
def evaluate(net, a, rows, step):
    net.eval()
    is_image = a.kind == "image"
    scores = {}
    for part in ("train", "validation"):
        if not rows[part]:
            continue
        squared = codec_squared = reference_power = count = 0
        output_power = cross = spectral_error = spectral_power = 0.0
        for i, row in enumerate(rows[part][: a.eval_items]):
            x = example(
                a.kind,
                a.manifest.parent / row["file"],
                random.Random(i + 73),
                a.edge,
                a.blocks,
                a.device,
            )
            if is_image:
                with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
                    image_forward = (
                        net.visual.reconstruct_image
                        if isinstance(net, JointAVReconstructor)
                        else net
                    )
                    direct, pred = image_forward(
                        x,
                        sample=True,
                        references=image_references(a, row, a.device),
                        generator=torch.Generator(device=a.device).manual_seed(i + 73),
                    )
                target = x.permute(0, 3, 1, 2).float() / 255
                pred = pred.float().clamp(0, 1)
                codec_squared += (
                    (direct.float().clamp(0, 1) - target).square().sum().item()
                )
            else:
                pred, _ = net(x)
                target = x
                output_power += pred.square().sum().item()
                cross += (pred * x).sum().item()
                window = torch.hann_window(1024, device=x.device)

                def magnitude(wave):
                    return torch.stft(
                        wave, 1024, 256, window=window, return_complex=True
                    ).abs()

                spec = magnitude(x)
                spectral_error += (spec - magnitude(pred)).square().sum().item()
                spectral_power += spec.square().sum().item()
            squared += (pred - target).square().sum().item()
            reference_power += target.square().sum().item()
            count += target.numel()
            if i == 0:
                stem = a.out / f"{part}-{step:06d}"
                if is_image:
                    for label, item in (
                        ("original", target),
                        ("codec", direct),
                        ("dit", pred),
                    ):
                        save_rgb(stem.with_name(stem.name + "-" + label + ".png"), item)
                else:
                    save_wave(stem.with_name(stem.name + "-original.wav"), target)
                    save_wave(stem.with_name(stem.name + "-recon.wav"), pred)
        if is_image:
            scores[f"{part}/codec_psnr"] = 10 * math.log10(
                count / max(codec_squared, 1e-12)
            )
        if not is_image and reference_power > 0:
            scores[f"{part}/rms_gain_db"] = 10 * math.log10(
                max(output_power, 1e-12) / reference_power
            )
            scores[f"{part}/waveform_cosine"] = cross / math.sqrt(
                max(1e-12, output_power * reference_power)
            )
            scores[f"{part}/stft_relative_error"] = math.sqrt(
                spectral_error / max(1e-12, spectral_power)
            )
        numerator = count if is_image else reference_power
        key = "psnr" if is_image else "waveform_snr_db"
        scores[f"{part}/{key}"] = 10 * math.log10(
            max(numerator, 1e-12) / max(squared, 1e-12)
        )
    net.train()
    return scores


def evaluate_auto(net, a, grouped, step):
    scores = {}
    for kind, subset in grouped.items():
        params = copy(a)
        params.kind = kind
        params.out = a.out / kind
        params.out.mkdir(exist_ok=True)
        if kind == "video":
            result = evaluate_video(net, params, subset, step)
        else:
            branch = net.sound if kind == "music" else net
            result = evaluate(branch, params, subset, step)
        for key, value in result.items():
            split, metric = key.split("/", 1)
            scores[f"{split}/{kind}/{metric}"] = value
    return scores


def codec_image_loss(pred, target, metric, objective):
    if objective == "picture":
        loss, terms = image_picture_objective(pred.float(), target, metric)
        return loss, {"codec_" + key: term for key, term in terms.items()}
    loss = F.l1_loss(pred.float(), target)
    return loss, {"codec_reconstruction_l1": loss}


def image_batch_loss(
    forward,
    pixels,
    metric,
    seed,
    codec_weight=0.0,
    references=(),
    codec_only=False,
    codec_objective="l1",
    codec_indices=None,
):
    target = pixels.permute(0, 3, 1, 2).float() / 255
    if codec_only:
        with torch.autocast(pixels.device.type, torch.bfloat16, enabled=pixels.is_cuda):
            direct = forward.decode(
                forward.encode_target_grid(pixels), *pixels.shape[1:3]
            )
        return codec_image_loss(direct, target, metric, codec_objective)
    with torch.autocast(pixels.device.type, torch.bfloat16, enabled=pixels.is_cuda):
        outputs = forward(
            pixels,
            generator=torch.Generator(device=pixels.device).manual_seed(seed),
            supervise_codec=codec_weight > 0,
            codec_indices=codec_indices,
            references=references,
        )
    flow, pred = outputs[:2]
    loss, terms = image_objective(pred.float(), target, flow, metric)
    if codec_weight > 0:
        direct_loss, direct_terms = codec_image_loss(
            outputs[2],
            target if codec_indices is None else target[codec_indices],
            metric,
            codec_objective,
        )
        loss = loss + codec_weight * direct_loss
        terms.update(direct_terms)
    return loss, terms


def backward_image_pack(forward, a, items, metric, seed):
    # Group matching native shapes. Only the current microbatch lives on the GPU.
    by_shape = {}
    for row in items:
        x = example("image", a.manifest.parent / row["file"], None, a.edge, 1, "cpu")
        refs = image_references(a, row, "cpu")
        layout = (x.shape[1:], tuple(ref.shape[1:] for ref in refs))
        by_shape.setdefault(layout, []).append((x, refs))
    totals = {}
    offset = 0
    selected = None
    if a.image_codec_samples:
        selected = set(
            random.Random(seed + 34729).sample(range(len(items)), a.image_codec_samples)
        )
    for group in by_shape.values():
        for i in range(0, len(group), a.image_microbatch):
            batch = group[i : i + a.image_microbatch]
            x = torch.cat([item[0] for item in batch]).to(a.device)
            refs = tuple(
                torch.cat(images).to(a.device)
                for images in zip(*(item[1] for item in batch), strict=True)
            )
            indices = None
            fraction = 1.0
            if selected is not None:
                indices = [j for j in range(len(x)) if offset + j in selected]
                # The outer microbatch weight is B/N. Normalize the auxiliary
                # loss over the selected examples, leaving all main terms intact.
                fraction = len(indices) * len(items) / (len(x) * len(selected))
            loss, terms = image_batch_loss(
                forward,
                x,
                metric,
                seed + offset,
                a.image_codec_weight * fraction,
                refs,
                a.image_codec_only,
                a.image_codec_objective,
                indices,
            )
            if selected is not None:
                terms = {
                    k: v * fraction if k.startswith("codec_") else v
                    for k, v in terms.items()
                }
            weight = len(x) / len(items)
            (loss * weight).backward()
            for key, value in dict(loss=loss, **terms).items():
                totals[key] = totals.get(key, 0) + value.detach() * weight
            offset += len(x)
    return totals.pop("loss"), totals


def main(a):
    if (
        min(a.steps, a.eval_every, a.eval_items, a.blocks) < 1
        or a.edge < 32
        or a.lr <= 0
        or a.warmup < 0
    ):
        raise ValueError("invalid training or evaluation dimensions")
    if a.check and a.resume:
        raise ValueError("use an independent output directory for a smoke check")
    raw = a.manifest.read_bytes()
    rows = json.loads(raw)
    if not all(rows.get(s) for s in ("train", "validation")):
        raise ValueError("expected nonempty train and validation sets")
    auto = a.kind == "auto"
    grouped = {}
    if auto:
        for part in ("train", "validation"):
            for row in rows[part]:
                row["_kind"] = kind = media_kind(a.manifest.parent / row["file"])
                grouped.setdefault(kind, {"train": [], "validation": []})[part].append(
                    row
                )
    is_image = a.kind == "image"
    if (
        (a.image_codec_lr_scale != 1 or a.image_codec_samples)
        and auto
        and set(grouped) != {"image"}
    ):
        raise ValueError(
            "image codec sampling and learning-rate options require an image-only manifest"
        )
    if a.sequence_length is not None:
        if a.sequence_length < 1 or a.image_microbatch < 1:
            raise ValueError("sequence length and image microbatch must be positive")
        if auto and len(grouped) != 1:
            raise ValueError(
                "explicit sequence packing currently expects one media type per manifest"
            )
        if not (is_image or (auto and set(grouped) == {"image"})):
            a.blocks = a.sequence_length
    pack = (
        a.sequence_length
        if (is_image or (auto and set(grouped) == {"image"})) and a.sequence_length
        else 1
    )
    expected = {
        "image": "COCO 2017",
        "music": "MAESTRO v3",
        "video-audio": "Kinetics-600",
    }
    dataset = rows.get("dataset") or rows.get("metadata", {}).get("dataset")
    if a.kind == "video":
        if any(
            "file" not in r or not ("used_frames" in r or "source_seconds" in r)
            for part in ("train", "validation")
            for r in rows[part]
        ):
            raise ValueError(
                "joint training requires a video manifest with file paths and usable lengths"
            )
    elif not auto and dataset != expected[a.kind]:
        raise ValueError(f"manifest does not match {a.kind}")
    if a.gpu_memory_limit_gib is not None:
        device = torch.device(a.device)
        if (
            device.type != "cuda"
            or not math.isfinite(a.gpu_memory_limit_gib)
            or a.gpu_memory_limit_gib <= 0
        ):
            raise ValueError(
                "GPU memory limit requires CUDA and a positive finite GiB value"
            )
        budget = a.gpu_memory_limit_gib * 1024**3
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(device)
        if budget > free:
            raise ValueError(
                "requested GPU memory budget exceeds currently free memory"
            )
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    a.out.mkdir(exist_ok=True, parents=True)
    checkpoint = a.out / "checkpoint.pt"
    if a.resume != checkpoint.exists() or (not a.resume and any(a.out.iterdir())):
        raise ValueError("use a fresh output directory, or --resume its checkpoint")
    is_video = a.kind == "video"
    if a.music_manifest and not is_video:
        raise ValueError("--music-manifest is for the joint video trainer")
    music_rows = None
    if a.music_manifest:
        music_raw = a.music_manifest.read_bytes()
        music_data = json.loads(music_raw)
        if music_data.get("dataset") != "MAESTRO v3" or not music_data["train"]:
            raise ValueError("expected a populated music manifest")
        music_rows = music_data["train"]
    weights = None
    init_path = checkpoint if a.resume else a.init
    if init_path:
        weights = torch.load(
            init_path, map_location="cpu", weights_only=True, mmap=True
        )
    audio_weights = None
    if a.audio_init:
        audio_weights = audio_state(
            torch.load(a.audio_init, map_location="cpu", weights_only=True, mmap=True)[
                "model"
            ]
        )
    if a.audio_architecture is None:
        if a.resume:
            a.audio_architecture = weights["config"].get("audio_architecture", "legacy")
        elif audio_weights is not None:
            a.audio_architecture = audio_architecture_from_state(audio_weights)
        elif weights and (
            any(k.startswith("sound.") for k in weights["model"])
            or (not is_image and "analysis" not in weights["model"])
        ):
            a.audio_architecture = audio_architecture_from_state(weights["model"])
        else:
            a.audio_architecture = "patch"
    if a.audio_architecture == "codec-only" and not (
        a.kind in ("music", "video-audio") or (auto and set(grouped) == {"music"})
    ):
        raise ValueError("direct legacy codec is an audio-only diagnostic")
    if a.av_fusion is None:
        if (
            (is_video or auto)
            and weights
            and (
                a.resume
                or "visual.analysis" in weights["model"]
                and audio_weights is None
            )
        ):
            a.av_fusion = (
                "dense" if "fusion.encode.weight" in weights["model"] else "add"
            )
        elif a.audio_architecture == "patch" and (
            is_video or (auto and "video" in grouped)
        ):
            a.av_fusion = "dense"
        else:
            a.av_fusion = "add"
    if a.av_fusion == "dense" and not (is_video or auto):
        raise ValueError("dense AV fusion is for joint video reconstruction")
    net = (
        JointAVReconstructor(a.audio_architecture, a.av_fusion)
        if is_video or auto
        else ImageReconstructor()
        if is_image
        else make_audio(a.audio_architecture)
    ).to(a.device)
    if a.init:
        state = weights["model"]
        if (
            (is_video or auto)
            and audio_weights is not None
            and "visual.analysis" in state
        ):
            net.visual.load_state_dict(
                {k[7:]: v for k, v in state.items() if k.startswith("visual.")}
            )
            if net.fusion is not None and "fusion.encode.weight" in state:
                net.fusion.load_state_dict(
                    {k[7:]: v for k, v in state.items() if k.startswith("fusion.")}
                )
        elif (is_video or auto) and "analysis" in state:
            net.visual.load_state_dict(state, strict=True)
        elif (is_video or auto) and "visual.analysis" not in state:
            net.sound.load_state_dict(audio_state(state), strict=True)
        elif not (is_video or auto) and "visual.analysis" in state:
            prefix = "visual." if is_image else "sound."
            net.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )
        else:
            net.load_state_dict(state, strict=True)
        del state
        del weights
    video_codec_digest = None
    if a.frozen_image_codec:
        video_codec_digest = hashlib.sha256(
            a.frozen_image_codec.read_bytes()
        ).hexdigest()
        codec = torch.load(a.frozen_image_codec, map_location="cpu", weights_only=True)
        with torch.no_grad():
            net.analysis.copy_(codec["basis"])
            net.synthesis.copy_(codec["basis"])
        net.decoder.load_state_dict(codec["repair"])
        net.analysis.requires_grad_(False)
        net.synthesis.requires_grad_(False)
        net.decoder.requires_grad_(False)
    if a.image_codec_only:
        net.condition.requires_grad_(False)
        net.head.requires_grad_(False)
    metric = None
    if audio_weights is not None:
        net.sound.load_state_dict(audio_weights)
    if (
        (is_image and (not a.image_codec_only or a.image_codec_objective == "picture"))
        or is_video
        or (auto and set(grouped) != {"music"})
    ):
        if a.perceptual_cache:
            torch.hub.set_dir(str(a.perceptual_cache))
        metric = (
            LPIPS(net="squeeze", verbose=False)
            .to(a.device)
            .eval()
            .requires_grad_(False)
        )
    params = net.parameters()
    if a.frozen_image_codec or a.image_codec_only:
        params = (p for p in net.parameters() if p.requires_grad)
    if a.image_codec_lr_scale != 1:
        visual = net.visual if auto else net
        codec_ids = {
            id(p)
            for p in (visual.analysis, visual.synthesis, *visual.decoder.parameters())
        }
        params = [
            {"params": [p for p in net.parameters() if id(p) not in codec_ids]},
            {
                "params": [p for p in net.parameters() if id(p) in codec_ids],
                "lr_scale": a.image_codec_lr_scale,
            },
        ]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    signature = dict(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        kind=a.kind,
        seed=a.seed,
        edge=a.edge,
        blocks=a.blocks,
        steps=a.steps,
        warmup=a.warmup,
        lr=a.lr,
    )
    if a.image_codec_weight:
        signature["image_codec_weight"] = a.image_codec_weight
    if a.image_codec_samples:
        signature["image_codec_samples"] = a.image_codec_samples
    if a.schedule_steps:
        signature["schedule_steps"] = a.schedule_steps
    if video_codec_digest:
        signature["frozen_image_codec_sha256"] = video_codec_digest
    if a.image_codec_only:
        signature["image_codec_only"] = True
    if a.image_codec_objective != "l1":
        signature["image_codec_objective"] = a.image_codec_objective
    if a.image_codec_lr_scale != 1:
        signature["image_codec_lr_scale"] = a.image_codec_lr_scale
    if a.av_fusion != "add":
        signature["av_fusion"] = a.av_fusion
    if a.audio_architecture != "legacy":
        signature["audio_architecture"] = a.audio_architecture
    if a.sequence_length is not None:
        signature.update(
            sequence_length=a.sequence_length, image_microbatch=a.image_microbatch
        )
    if is_video or auto:
        signature.update(
            audio_weight=a.audio_weight,
            music_sha256=hashlib.sha256(music_raw).hexdigest() if music_rows else None,
        )
    first = 0
    if a.resume:
        ck = weights
        if ck["config"] != signature:
            raise ValueError("resume configuration differs")
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        first = ck["step"]
        del ck
    run = None
    if not a.check:
        import swanlab

        rid = a.out / "swan-id"
        run = swanlab.init(
            project="wispell-video",
            name=f"{'-'.join(sorted(grouped)) if auto else a.kind}-reconstruction"
            + (f"-{a.audio_architecture}" if a.audio_architecture != "legacy" else "")
            + ("-dense" if a.av_fusion == "dense" else ""),
            mode="online",
            on_online_error="raise",
            config=signature,
            log_dir=str(a.out / "swanlog"),
            **({"id": rid.read_text().strip(), "resume": "must"} if a.resume else {}),
        )
        rid.write_text(run.id)
    train = rows["train"]
    if music_rows:
        train = train + music_rows

    @lru_cache(maxsize=2)
    def order(epoch):
        permutation = list(range(len(train)))
        random.Random(a.seed + epoch).shuffle(permutation)
        return permutation

    def index_at(position):
        epoch, offset = divmod(position, len(train))
        return order(epoch)[offset]

    for step in range(first + 1, (1 if a.check else a.steps) + 1):
        seed = a.seed + step
        position = (step - 1) * pack
        index = index_at(position)
        music_only = music_rows is not None and index >= len(rows["train"])
        kind = train[index]["_kind"] if auto else "music" if music_only else a.kind
        if kind != "video" and pack == 1:
            manifest = a.music_manifest if music_only else a.manifest
            x = example(
                kind,
                manifest.parent / train[index]["file"],
                random.Random(seed),
                a.edge,
                a.blocks,
                a.device,
            )
        schedule_steps = a.schedule_steps or a.steps
        warm = min(a.warmup, schedule_steps)
        progress = max(0, (step - warm) / max(1, schedule_steps - warm))
        lr = (
            a.lr
            * min(1, step / max(1, warm))
            * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        )
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        optimizer.zero_grad(set_to_none=True)
        if kind == "video":
            loss, terms = video_step(net, a, train[index], seed, metric)
        elif kind == "image":
            image_forward = net.visual.reconstruct_image if auto else net
            if pack > 1:
                items = [train[index_at(position + i)] for i in range(pack)]
                loss, terms = backward_image_pack(image_forward, a, items, metric, seed)
            else:
                loss, terms = image_batch_loss(
                    image_forward,
                    x,
                    metric,
                    seed,
                    a.image_codec_weight,
                    image_references(a, train[index], a.device),
                    a.image_codec_only,
                    a.image_codec_objective,
                )
        else:
            sound_branch = net.sound if auto or music_only else net
            pred, _ = sound_branch(x)
            loss, terms = audio_objective(pred, x)
        if pack == 1:
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        if not (torch.isfinite(loss) and grad > 0):
            raise RuntimeError("invalid objective or gradient")
        if not a.check:
            optimizer.step()
        record = {
            "train/loss": float(loss.detach()),
            "train/grad_norm": float(grad),
            "train/tokens": pack
            if kind == "image"
            else (x.shape[-1] // SAMPLES if kind != "video" else a.blocks),
            "train/lr": lr,
            **{"train/" + k: float(v.detach()) for k, v in terms.items()},
        }
        if torch.device(a.device).type == "cuda":
            record["train/peak_reserved_gib"] = (
                torch.cuda.max_memory_reserved(a.device) / 1024**3
            )
        if a.image_codec_lr_scale != 1:
            record["train/codec_lr"] = lr * a.image_codec_lr_scale
        if a.check or step % a.eval_every == 0 or step == a.steps:
            if auto:
                record.update(evaluate_auto(net, a, grouped, step))
            else:
                evaluate_fn = evaluate_video if is_video else evaluate
                record.update(evaluate_fn(net, a, rows, step))
            if not a.check:
                atomic_save(
                    dict(
                        step=step,
                        config=signature,
                        model=net.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                    checkpoint,
                )
        with (a.out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(dict(step=step, **record)) + "\n")
        if run:
            swanlab.log(record, step=step)
        print(step, record, flush=True)
    if run:
        swanlab.finish()


if __name__ == "__main__":
    if "--packed" in sys.argv[1:]:
        from train_mixed_reconstruction import cli

        cli([arg for arg in sys.argv[1:] if arg != "--packed"])
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--kind",
        choices=["auto", "image", "music", "video", "video-audio"],
        default="auto",
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    start = p.add_mutually_exclusive_group()
    start.add_argument(
        "--init", type=Path, help="matching vision or audio model checkpoint"
    )
    start.add_argument("--resume", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="forward, backward and sample export without updating weights or online logging",
    )
    p.add_argument("--perceptual-cache", type=Path)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument(
        "--schedule-steps",
        type=int,
        help="use the opening steps of a longer cosine schedule for a matched short run",
    )
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--eval-items", type=int, default=4)
    p.add_argument("--image-codec-lr-scale", type=float, default=1.0)
    p.add_argument(
        "--image-codec-samples",
        type=int,
        help="directly decode this many randomly chosen images per packed update",
    )
    p.add_argument(
        "--image-codec-objective",
        choices=("l1", "picture"),
        default="l1",
        help="direct image supervision: RGB L1 or image MS-STTD plus 0.05 LPIPS",
    )
    codec_mode = p.add_mutually_exclusive_group()
    codec_mode.add_argument(
        "--frozen-image-codec",
        type=Path,
        help="load and freeze video basis and RGB repair weights",
    )
    codec_mode.add_argument(
        "--image-codec-only",
        action="store_true",
        help="train only the image analysis and synthesis path with the selected direct image loss",
    )
    p.add_argument(
        "--image-codec-weight",
        type=float,
        default=0.0,
        help="weight of the auxiliary direct image loss through the codec",
    )
    p.add_argument("--edge", type=int, default=512)
    p.add_argument("--blocks", type=int)
    p.add_argument(
        "--sequence-length",
        type=int,
        help="independent pictures or consecutive sound/video blocks per optimizer update",
    )
    p.add_argument("--image-microbatch", type=int, default=4)
    p.add_argument(
        "--audio-architecture",
        choices=["legacy", "patch", "patch256", "codec-only"],
        default=None,
    )
    p.add_argument("--av-fusion", choices=["add", "dense"])
    p.add_argument("--audio-weight", type=float, default=1.0)
    p.add_argument(
        "--audio-init",
        type=Path,
        help="optional music weights for the joint sound branch",
    )
    p.add_argument(
        "--music-manifest",
        type=Path,
        help="interleave pure music in the joint video optimizer",
    )
    p.add_argument("--seed", type=int, default=1981)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--gpu-memory-limit-gib",
        type=float,
        help="upper bound for the CUDA caching allocator in this process",
    )
    args = p.parse_args()
    if args.schedule_steps is not None and args.schedule_steps < args.steps:
        p.error("schedule length must cover all training steps")
    if args.image_codec_samples is not None and (
        args.kind not in ("auto", "image")
        or not args.sequence_length
        or args.sequence_length <= 1
        or not 1 <= args.image_codec_samples <= args.sequence_length
        or args.image_codec_weight <= 0
    ):
        p.error(
            "sampled direct image loss needs a positive weight and a sample count within the image pack"
        )
    if args.image_codec_objective == "picture" and not (
        args.image_codec_weight > 0 or args.image_codec_only
    ):
        p.error(
            "picture codec objective requires positive codec weight or codec-only training"
        )
    if args.image_codec_lr_scale != 1 and (
        not math.isfinite(args.image_codec_lr_scale)
        or args.image_codec_lr_scale <= 0
        or args.kind not in ("image", "auto")
        or args.frozen_image_codec
        or args.image_codec_only
    ):
        p.error(
            "codec learning rate multiplier requires joint image training and a positive finite scale"
        )
    if (args.frozen_image_codec or args.image_codec_only) and (
        args.kind != "image" or args.image_codec_weight
    ):
        p.error(
            "isolated image experiments require --kind image and no auxiliary codec weight"
        )
    if args.image_codec_weight < 0 or not math.isfinite(args.image_codec_weight):
        p.error("image codec weight must be finite and nonnegative")
    if args.audio_weight <= 0 or not math.isfinite(args.audio_weight):
        p.error("audio weight must be finite and positive")
    if args.audio_init and (args.kind not in ("video", "auto") or args.resume):
        p.error("--audio-init is for initializing a new joint video run")
    if args.blocks is None:
        args.blocks = 2 if args.kind in ("auto", "video") else 24
    main(args)
