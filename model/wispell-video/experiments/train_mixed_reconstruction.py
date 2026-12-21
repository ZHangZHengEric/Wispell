"""Train one observed-media model on random mixed sequences with torchrun or one GPU."""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import torch
import torch.distributed as dist
from torch.nn import functional as F
from lpips import LPIPS

from continuous_media_eval import music_batches, video_batches
from packed_media import MediaPacks
from render_media_av import aligned_audio, read_video_window
from still_and_sound import JointAVReconstructor, image_picture_objective
from train_media_reconstruction import example
from wispell_video.model import SAMPLE_RATE, SAMPLES
from train_joint_velocity import average_gradients, rgb
from train_velocity_picture import atomic_save
from wispell_video.picture_loss import joint_picture_loss, ms_sttd_chunk


def reduce_sum(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def audio_windows(valid, size):
    padded = F.pad(valid.float(), (size // 2, size // 2), mode="reflect")
    return padded.unfold(-1, size, size // 4).amin(-1).bool()


WINDOWS = (256, 512, 1024)


def read_music_blocks(path, start, n):
    """Seek before the target so the resampling filter has real left context."""
    first, end = start * SAMPLES, (start + n) * SAMPLES
    samples = []
    cursor = first
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        origin = (stream.start_time or 0) * stream.time_base
        seek_second = max(0, first // SAMPLE_RATE - 1)
        if seek_second:
            container.seek(
                int((origin + seek_second) / stream.time_base), stream=stream
            )
        convert = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        def append(frame):
            nonlocal cursor
            pos = round((frame.pts * frame.time_base - origin) * SAMPLE_RATE)
            stop = min(end, pos + frame.samples)
            if pos > cursor:
                raise ValueError(f"gap in music at sample {cursor} in {path}")
            if stop > cursor:
                samples.append(
                    torch.from_numpy(
                        frame.to_ndarray()[0, cursor - pos : stop - pos].copy()
                    )
                )
                cursor = stop

        for frame in container.decode(stream):
            for chunk in convert.resample(frame):
                append(chunk)
            if cursor == end:
                break
        else:
            for chunk in convert.resample(None):
                append(chunk)
    if cursor != end:
        raise ValueError(f"incomplete music block in {path}")
    return torch.cat(samples)[None]


def prepare(pack):
    prepared = []
    # Images, video, music, valid audio samples, three STFT window counts, and AV.
    counts = [0] * 8
    for kind, row, start, n in pack:
        wave = valid = None
        if kind == "video":
            counts[1] += n
            wave, valid = aligned_audio(Path(row["file"]), start, n)
            counts[7] += int(valid.reshape(n, -1).any(-1).sum())
        elif kind == "music":
            counts[2] += n
            wave = read_music_blocks(row["file"], start, n)
            valid = torch.ones_like(wave, dtype=torch.bool)
        else:
            counts[0] += 1
        if valid is not None and valid.any():
            counts[3] += int(valid.sum())
            for j, size in enumerate(WINDOWS):
                counts[4 + j] += int(audio_windows(valid, size).sum())
        prepared.append((kind, row, start, n, wave, valid))
    return prepared, counts


def shared_codec_positions(start, length, seed):
    """Draw one content position in each 8, even across pack and rank boundaries."""
    end = start + length
    positions = set()
    for group in range(start // 8, (end + 7) // 8):
        pick = group * 8 + random.Random((group << 64) + seed).randrange(8)
        if start <= pick < end:
            positions.add(pick - start)
    return positions


def direct_spans(items, positions):
    # Counts are positions of each type, then valid audio samples for the loss.
    counts = [0] * 5
    selected, offset = [], 0
    for kind, _, _, n, _, valid in items:
        take = [i for i in range(n) if offset + i in positions]
        selected.append(take)
        offset += n
        for i in take:
            num_valid = int(valid.reshape(n, -1)[i].sum()) if valid is not None else 0
            category = (
                0
                if kind == "image"
                else 3
                if kind == "music"
                else 2
                if num_valid
                else 1
            )
            counts[category] += 1
            counts[4] += num_valid
    return selected, counts


def audio_terms(pred, target, valid, counts):
    delta = (pred - target).abs()
    wave = delta.masked_select(valid).sum() / counts[3]
    spec = wave.new_zeros(())
    bands = sum(n > 0 for n in counts[4:7])
    for size, denominator in zip(WINDOWS, counts[4:7]):
        if denominator:
            window = torch.hann_window(size, device=target.device)

            def spectrum(x):
                return (
                    torch.stft(
                        x.float(), size, size // 4, window=window, return_complex=True
                    )
                    .abs()
                    .log1p()
                )

            error = (spectrum(pred) - spectrum(target)).abs().mean(1)
            spec = (
                spec
                + error.masked_select(audio_windows(valid, size)).sum()
                / denominator
                / bands
            )
    return wave + 0.1 * spec


def direct_audio_waveform(codec, wave, valid):
    reconstructed, _ = codec(wave.masked_fill(~valid, 0))
    return reconstructed.float()


def audio_coefficient_loss(codes, wave, valid, inverse, valid_patches):
    """Fit decoder inputs to the least-squares codes of complete observed patches."""
    with torch.no_grad():
        reference = wave.reshape(-1, inverse.shape[1]).float() @ inverse.T
        keep = valid.reshape(-1, inverse.shape[1]).all(dim=1)
    error = (codes.reshape_as(reference).float() - reference).abs().mean(-1)
    return (error * keep).sum() / max(1, valid_patches)


def video_picture(pred, gt, metric):
    sttd = ms_sttd_chunk(pred - gt, len(gt), len(gt) - 1)
    pad = (0, max(0, 64 - gt.shape[-1]), 0, max(0, 64 - gt.shape[-2]))
    lp = metric(
        F.pad(pred.clamp(0, 1), pad, mode="replicate"),
        F.pad(gt, pad, mode="replicate"),
        normalize=True,
    ).mean()
    return joint_picture_loss(sttd, lp)


def visual_input(row, edge, device):
    def read(path):
        return example("image", Path(path), None, edge, 1, device)

    return read(row["file"]), tuple(read(p) for p in row.get("references", []))


def load_span(item, edge, device):
    kind, row, start, n, wave, valid = item
    x, refs = None, ()
    if kind == "image":
        x, refs = visual_input(row, edge, device)
    elif kind == "video":
        x = read_video_window(
            Path(row["file"]), start, n, edge, include_previous=False
        ).to(device)
    if wave is not None:
        wave, valid = wave.to(device), valid.to(device)
    return x, refs, wave, valid


def link_sequence_history(items, inputs):
    """Fill only from already observed blocks of this source in this pack."""
    ends = {}
    for (kind, row, start, n, *_), (clip, *_) in zip(items, inputs, strict=True):
        if kind != "video":
            continue
        # MediaPacks keeps a distinct row object for each source range.
        previous = ends.get((id(row), start))
        if previous is not None:
            clip[0].copy_(previous)
        ends[id(row), start + n] = clip[-1]
    return inputs


def load_cpu_pack(packs, pack_id, edge, readers=None):
    spans = packs.pack(pack_id)
    if readers is None:
        items, counts = prepare(spans)
        inputs = [load_span(item, edge, "cpu") for item in items]
        return items, counts, link_sequence_history(items, inputs)

    def decode(span):
        (item,), counts = prepare([span])
        return item, counts, load_span(item, edge, "cpu")

    items, counts, inputs = zip(*readers.map(decode, spans))
    return items, list(map(sum, zip(*counts))), link_sequence_history(items, inputs)


def stage_inputs(inputs, device):
    def send(t):
        return t.to(device, non_blocking=True) if t is not None else None

    return [
        (send(x), tuple(send(r) for r in refs), send(wav), send(mask))
        for x, refs, wav, mask in inputs
    ]


def span_losses(
    net,
    metric,
    item,
    selected,
    counts,
    selected_count,
    edge,
    device,
    seed,
    loaded=None,
    condition=None,
    inverse=None,
    valid_patches=0,
    audio_selection=(),
    selected_audio_samples=0,
    video_codec_loss="picture",
    image_codec_loss="picture",
    endpoint_loss="picture",
    quality=None,
    split_audio=False,
    local_grid_scale=None,
):
    kind, row, start, n, wave, valid = item
    flow = picture = direct = audio = torch.zeros((), device=device)
    coeff = audio_direct = flow
    codes = None
    x, refs, wave, valid = load_span(item, edge, device) if loaded is None else loaded
    options = {} if condition is None else {"block_condition": condition}
    if kind == "music":
        sound, _ = net.reconstruct_music(wave, **options)
        if inverse is not None:
            codes = condition[None]
    elif kind == "image":
        gt = rgb(x[:, None])
        with torch.autocast("cuda", torch.bfloat16):
            outputs = net.reconstruct_image(
                x,
                generator=torch.Generator(device=device).manual_seed(seed),
                references=refs,
                supervise_codec=bool(selected),
                **options,
            )
        flow, pred = outputs[:2]
        if endpoint_loss == "rgb_mse":
            picture = F.mse_loss(pred.float(), gt)
        else:
            picture, _ = image_picture_objective(pred.float(), gt, metric)
        if selected:
            if image_codec_loss == "rgb_mse":
                direct = F.mse_loss(outputs[2].float(), gt)
            else:
                direct, _ = image_picture_objective(outputs[2].float(), gt, metric)
        sound = None
    else:
        clip = x
        with torch.autocast("cuda", torch.bfloat16):
            if inverse is None:
                flow, pred, sound = net(clip, wave, valid, seed, **options)
            else:
                flow, pred, sound, codes = net(
                    clip, wave, valid, seed, return_audio_codes=True, **options
                )
        gt = rgb(clip[1:])
        if endpoint_loss == "rgb_mse":
            picture = F.mse_loss(pred.float(), gt)
        else:
            picture = video_picture(pred.float(), gt, metric)
        for i in selected:
            frames = clip[i + 1 : i + 2]
            with torch.autocast("cuda", torch.bfloat16):
                rec = net.visual.decode(net.visual.encode(frames), *frames.shape[2:4])
            target = rgb(frames)
            if quality is not None:
                quality.picture(kind, rec, target, True)
            if video_codec_loss == "rgb_mse":
                direct = direct + F.mse_loss(rec.float(), target)
            else:
                direct = direct + video_picture(rec.float(), target, metric)
    if quality is not None and kind != "music":
        quality.picture(kind, pred, gt)
        if kind == "image" and selected:
            quality.picture(kind, outputs[2], gt, True)
    if sound is not None:
        if quality is not None:
            quality.audio(kind, sound, wave, valid)
        audio = audio_terms(sound.float(), wave, valid, counts)
        if split_audio and kind == "video":
            condition.audio_grad = torch.autograd.grad(
                audio, condition, retain_graph=True
            )[0]
        if audio_selection and selected_audio_samples:
            ix = list(audio_selection)
            w = wave.reshape(n, -1)[ix].reshape(1, -1)
            mask = valid.reshape(n, -1)[ix].reshape_as(w)
            recon = direct_audio_waveform(net.sound, w, mask)
            if quality is not None:
                quality.audio(kind, recon, w, mask, True)
            audio_direct = (recon - w).abs().masked_select(
                mask
            ).sum() / selected_audio_samples
    if kind != "music" and getattr(net, "energy_weight", 0):
        from condition_energy import auxiliary_score

        with torch.autocast("cuda", torch.bfloat16):
            extra = auxiliary_score(net, kind, condition, x, refs, valid, seed)
        if extra is not None:
            flow = flow + net.energy_weight * extra
    if codes is not None:
        coeff = audio_coefficient_loss(codes, wave, valid, inverse, valid_patches)
    weight = n / max(1, sum(counts[:2]))
    if local_grid_scale is not None and kind != "music":
        # Only the auxiliary grid loss is restricted. The same forward graph
        # still carries the decoded picture loss back to the packed condition.
        targets = tuple(p for p in net.visual.head.parameters() if p.requires_grad)
        torch.autograd.backward(flow * weight * local_grid_scale, inputs=targets, retain_graph=True)
        flow = flow.detach()
    return torch.stack(
        (
            flow * weight,
            picture * weight,
            direct / max(1, selected_count),
            audio,
            coeff,
            audio_direct,
        )
    )


def measure_fusion_gradients(losses, audio_weight, weight):
    # Use the same forward graph and normalization as the optimizer. autograd.grad
    # leaves accumulated parameter gradients untouched.
    (visual,) = torch.autograd.grad(losses[:3].sum(), weight, retain_graph=True)
    (audio,) = torch.autograd.grad(audio_weight * losses[3], weight, retain_graph=True)
    v, a = visual.flatten(), audio.flatten()
    nv, na = v.norm(), a.norm()
    defined = (nv * na) > 0
    cosine = torch.where(defined, torch.dot(v, a) / (nv * na).clamp_min(1e-30), 0.0)
    return torch.stack((nv, na, cosine, defined.float(), nv.new_ones(())))


def sync_gradients(params, device):
    if dist.is_initialized():
        used = reduce_sum(
            torch.tensor(
                [p.grad is not None for p in params], device=device, dtype=torch.int32
            )
        )
        for p, flag in zip(params, used.tolist()):
            if flag and p.grad is None:
                p.grad = torch.zeros_like(p)
        average_gradients(params)


@torch.inference_mode()
def score(net, packs, a, device):
    net.eval()
    out = {}
    for kind, parts in packs.grouped.items():
        for part, rows in parts.items():
            sums = {}

            def accumulate(key, error, power):
                values = sums.setdefault(key, [0.0, 0.0])
                values[0] += float(error)
                values[1] += float(power)

            for j, row in enumerate(rows[: a.eval_items]):
                start = row.get("start_block", 0)
                seed = a.seed + j

                def score_visual(gt, rec, pred):
                    if a.micro_checkpoint:
                        grid = net.visual.head.eval_base
                        with torch.autocast("cuda", torch.bfloat16):
                            base = net.visual.decode(grid, *gt.shape[-2:])
                        accumulate("base_psnr", (base.float().clamp(0, 1) - gt).square().sum(), gt.numel())
                        net.visual.head.eval_base = None
                    for key, y in (("codec_psnr", rec), ("dit_psnr", pred)):
                        accumulate(
                            key, (y.float().clamp(0, 1) - gt).square().sum(), gt.numel()
                        )

                def score_audio(wav, mask, snd):
                    if snd is None or not mask.any():
                        return
                    power = wav[mask].square().sum()
                    accumulate("snr", (snd.float() - wav)[mask].square().sum(), power)
                    if a.audio_direct_weight:
                        direct = direct_audio_waveform(net.sound, wav, mask)
                        accumulate(
                            "codec_snr", (direct - wav)[mask].square().sum(), power
                        )

                if kind == "image":
                    x, refs = visual_input(row, a.edge, device)
                    with torch.autocast("cuda", torch.bfloat16):
                        rec, pred = net.reconstruct_image(
                            x,
                            sample=True,
                            references=refs,
                            generator=torch.Generator(device=device).manual_seed(seed),
                        )
                    score_visual(rgb(x[:, None]), rec, pred)
                elif kind == "video":
                    for frames, wav, mask, rec, pred, snd in video_batches(
                        net, row, a.edge, a.span, seed, device, sequence_length=a.length
                    ):
                        score_visual(rgb(frames), rec, pred)
                        score_audio(wav, mask, snd)
                else:
                    n = row.get("target_blocks", math.floor(row["seconds"] * 6) - start)
                    wave = read_music_blocks(row["file"], start, n).to(device)
                    for wav, snd in music_batches(
                        net, wave, a.span, sequence_length=a.length
                    ):
                        score_audio(wav, torch.ones_like(wav, dtype=torch.bool), snd)
            for key, (error, power) in sums.items():
                if power == 0 and key.endswith("snr"):
                    continue
                out[f"{part if part != 'train' else 'fixed_train'}/{kind}/{key}"] = (
                    10 * math.log10(max(power, 1e-15) / max(error, 1e-15))
                )
    net.train()
    return out


def main(a):
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if a.memory_gib:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(a.memory_gib * 2**30 / total, device)
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    packs = MediaPacks(
        [(k, p) for k in ("image", "music", "video") for p in getattr(a, k)],
        a.length,
        a.span,
        a.seed,
        a.image_repeat,
    )
    signature = {
        k: getattr(a, k)
        for k in (
            "seed",
            "length",
            "span",
            "edge",
            "steps",
            "warmup",
            "lr",
            "codec_lr",
            "audio_lr",
            "audio_weight",
        )
    }
    signature.update(manifests=packs.digests, world=world)
    if a.head_only_grid:
        signature["head_only_grid"] = True
    if a.endpoint_loss != "picture":
        signature["endpoint_loss"] = a.endpoint_loss
    if a.video_codec_loss != "picture":
        signature["video_codec_loss"] = a.video_codec_loss
    if a.codec_main_scale != 1:
        signature["codec_main_scale"] = a.codec_main_scale
    if a.shared_codec_sample:
        signature["codec_sampling"] = "one_in_eight_all_content"
    if a.audio_direct_weight:
        signature["audio_direct_weight"] = a.audio_direct_weight
    if a.audio_code_weight:
        signature["audio_code_weight"] = a.audio_code_weight
    if a.temporal:
        from temporal_media import TemporalAVReconstructor

        if a.learned_av:
            from learned_media import LearnedMedia

            if a.spatial_code:
                from spatial_media import SpatialMedia

                torch.backends.mha.set_fastpath_enabled(False)
                signature["spatial_code"] = True
                model_type = SpatialMedia
                if a.conditional_flow:
                    from conditional_media import ConditionalMedia
                    model_type = ConditionalMedia
                    signature["conditional_flow"] = "aligned-image-endpoint-v1"
                if a.micro_checkpoint:
                    from micro_media import MicroMedia
                    net = MicroMedia(a.micro_checkpoint).to(device)
                    signature["micro_source"] = a.micro_checkpoint.name
                else:
                    net = model_type(attention_residuals=a.attention_residuals).to(device)
            else:
                net = LearnedMedia(attention_residuals=a.attention_residuals).to(device)
            if a.cross_keep != 1:
                signature["cross_keep"] = a.cross_keep
            signature["structured_media"] = "learned-av-v1"
        elif a.structured_media:
            from structured_media import StructuredReconstructor

            net = StructuredReconstructor(
                attention_residuals=a.attention_residuals, aligned=True
            ).to(device)
            signature["structured_media"] = "spatial-spectral-v3"
        else:
            net = TemporalAVReconstructor(
                a.trunk_residual_scale, attention_residuals=a.attention_residuals
            ).to(device)
        if a.attention_residuals:
            signature["attention_residuals"] = True
        if a.trunk_residual_scale is not None:
            signature["trunk_residual_scale"] = a.trunk_residual_scale
        signature.update(
            time_trunk="micro4_4096_q32" if a.micro_checkpoint else "same_position_2layer_2048_top2of4",
            trunk_parameters=sum(p.numel() for p in net.trunk.parameters()),
        )
        if getattr(net.trunk, "bypass", False):
            signature["time_trunk"] = "none"
            if a.modality_probe:
                raise ValueError("The layer gradient probe requires an active time trunk")
    else:
        net = JointAVReconstructor("patch", "dense").to(device)
    net.visual.train_one_jump = a.one_jump
    net.visual.decoder.channels_last_repair = getattr(a, "channels_last_repair", False)
    if a.conditional_flow:
        signature["noise_std"] = net.visual.noise_std
        signature["zero_time_probability"] = 0.25
        if getattr(net.visual.head, "rollout_training", False):
            signature["zero_time_probability"] = 0.5
            signature["self_interpolation_probability"] = 0.25
            if getattr(net.visual.head, "cell_weight", 0):
                signature["cell_weight"] = net.visual.head.cell_weight
                signature["cell_floor"] = net.visual.head.cell_floor
    if a.one_jump:
        signature["one_jump"] = True
        signature["zero_time_probability"] = 0.25
        signature["min_remaining_for_loss"] = getattr(
            net.visual, "min_remaining", 1 / 16
        )
    if a.image_codec_loss != "picture":
        signature["image_codec_loss"] = a.image_codec_loss
    if a.image_repeat != 1:
        signature["image_repeat"] = a.image_repeat
    if a.layout_weight:
        if "cell_weight" not in signature:
            raise ValueError("layout supervision requires a cell objective")
        signature["layout_weight"] = net.visual.head.layout_weight = a.layout_weight
    codec = [
        net.visual.analysis,
        net.visual.synthesis,
        *net.visual.decoder.parameters(),
    ]
    audio = list(net.sound.parameters())
    if hasattr(net, "wave_head"):
        audio.extend(net.wave_head.parameters())
    if hasattr(net, "wave_encoder"):
        audio.extend(net.wave_encoder.parameters())
        signature["wave_analysis"] = "block_wave_head"
    ids = {id(p) for p in codec + audio}
    main_params = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    rates = (a.lr, a.codec_lr, a.audio_lr)
    opt = torch.optim.AdamW(
        [{"params": group} for group in (main_params, codec, audio)], fused=True
    )
    params = [p for p in net.parameters() if p.requires_grad]
    if a.perceptual_cache:
        torch.hub.set_dir(str(a.perceptual_cache))
    metric = None
    if "picture" in (a.endpoint_loss, a.image_codec_loss, a.video_codec_loss):
        metric = (
            LPIPS(net="squeeze", verbose=False).to(device).eval().requires_grad_(False)
        )
    ck = a.out / "checkpoint.pt"
    first = packs_seen = 0
    saved_wave_ema = None
    schedule_world = world
    epoch_phase = None
    if a.resume:
        state = torch.load(ck, map_location="cpu", mmap=True, weights_only=True)
        state["config"].setdefault("audio_weight", 1.0)
        old = dict(state["config"])
        epoch_phase = old.pop("epoch_phase", None)
        old_world = old["world"]
        schedule_world = old.pop("schedule_world", old_world)
        packs_seen = state.get("packs_seen", state["step"] * old_world)
        packs.shuffle_sources_after = old.pop("shuffle_sources_after", None)
        if a.resize_world:
            old["world"] = world
        if old != signature:
            raise ValueError("training configuration or manifests changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first = state["step"]
        saved_wave_ema = state.get("wave_ema")
        del state
    if epoch_phase is not None:
        if a.epochs is not None and epoch_phase["epochs"] != a.epochs:
            raise ValueError("resume epoch budget differs from saved phase")
    elif a.epochs is not None:
        epoch_phase = dict(
            epochs=a.epochs,
            start=packs_seen,
            warmup_packs=a.warmup * world,
            initial_scale=opt.param_groups[0]["lr"] / a.lr if first else 0.0,
        )
    if epoch_phase:
        signature["epoch_phase"] = epoch_phase
    if a.shuffle_sources and packs.shuffle_sources_after is None:
        packs.shuffle_sources_after = packs_seen * a.length
    if packs.shuffle_sources_after is not None:
        signature["shuffle_sources_after"] = packs.shuffle_sources_after
    if schedule_world != world:
        signature["schedule_world"] = schedule_world
    if world > 1:
        with torch.no_grad():
            for tensor in net.state_dict().values():
                dist.broadcast(tensor, src=0)
    wave_ema = None
    wave_decay = getattr(a, "wave_ema_decay", None)
    if rank == 0 and (saved_wave_ema is not None or wave_decay is not None):
        from wave_ema import WaveEMA

        if not hasattr(net, "wave_head"):
            raise ValueError("wave EMA requires a waveform head")
        wave_ema = WaveEMA(net.wave_head, first, wave_decay, saved_wave_ema)
    del saved_wave_ema
    run = None
    if rank == 0:
        if not a.resume and a.out.exists() and any(a.out.iterdir()):
            raise ValueError("use a fresh output directory")
        a.out.mkdir(parents=True, exist_ok=True)
        if not a.offline:
            import swanlab

            rid = a.out / "swan-id"
            run = swanlab.init(
                project="wispell-video",
                experiment_name="wispell-omni-micro4-4096" if a.micro_checkpoint else "conditional-E-spatial-20ep"
                if a.learned_av
                else "mixed-observed-time-trunk"
                if a.temporal
                else "packed-multimodal-reconstruction",
                mode="online",
                on_online_error="raise",
                config=signature,
                log_dir=str(a.out / "swanlog"),
                **(
                    {"id": rid.read_text().strip(), "resume": "must"}
                    if a.resume
                    else {}
                ),
            )
            rid.write_text(run.id)

    from mixed_quality import MixedQuality

    quality = MixedQuality(device)

    def record(step, result):
        if rank == 0:
            print(step, json.dumps(result), flush=True)
            with (a.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step, **result)) + "\n")
            if run:
                swanlab.log(result, step=step)

    if first == 0 and rank == 0:
        record(0, score(net, packs, a, device))
    if world > 1:
        dist.barrier()
    target_packs = (
        math.ceil(epoch_phase["epochs"] * packs.total / a.length)
        if epoch_phase
        else a.steps * schedule_world
    )
    last = first + max(0, math.ceil((target_packs - packs_seen) / world))
    end = min(last, a.stop_after or last)
    pool = (
        ThreadPoolExecutor(max_workers=1) if a.prefetch_packs and first < end else None
    )
    readers = (
        ThreadPoolExecutor(max_workers=a.read_workers)
        if pool and a.read_workers > 1
        else None
    )
    future = (
        pool.submit(load_cpu_pack, packs, packs_seen + rank, a.edge, readers)
        if pool
        else None
    )
    for step in range(first + 1, end + 1):
        begin = time.monotonic()
        pack_id = packs_seen + rank
        cpu_inputs = None
        if future is None:
            items, local_counts = prepare(packs.pack(pack_id))
        else:
            items, local_counts, cpu_inputs = future.result()
            future = (
                pool.submit(load_cpu_pack, packs, pack_id + world, a.edge, readers)
                if step < end
                else None
            )
        input_wait = time.monotonic() - begin
        packs_seen += world
        counts = reduce_sum(torch.tensor(local_counts, device=device)).tolist()
        if a.shared_codec_sample:
            positions = shared_codec_positions(pack_id * a.length, a.length, a.seed)
            selections, sample_counts = direct_spans(items, positions)
            sample_counts = reduce_sum(
                torch.tensor(sample_counts, device=device)
            ).tolist()
            visual_samples = sum(sample_counts[:3])
            audio_samples = sample_counts[4]
            sample_n = sum(sample_counts[:4])
        else:
            # Reproduce the visual-only sampler of saved runs, including rank offsets.
            nv = sum(counts[:2])
            sizes = [
                torch.zeros(1, dtype=torch.long, device=device) for _ in range(world)
            ]
            local_visual = torch.tensor([sum(local_counts[:2])], device=device)
            if world > 1:
                dist.all_gather(sizes, local_visual)
            offset = sum(v.item() for v in sizes[:rank])
            sample_n = (nv + 7) // 8
            selected = set(random.Random(a.seed + step).sample(range(nv), sample_n))
            visual_samples, audio_samples = sample_n, counts[3]
            selections = []
            for kind, _, _, n, _, _ in items:
                chosen = []
                if kind != "music":
                    chosen = [i for i in range(n) if i + offset in selected]
                    offset += n
                selections.append(chosen)
        schedule_step = packs_seen / schedule_world
        scale = min(1.0, schedule_step / a.warmup) * (
            0.1 + 0.45 * (1 + math.cos(math.pi * schedule_step / a.steps))
        )
        if epoch_phase:
            start = epoch_phase["start"]
            warm = min(epoch_phase["warmup_packs"], target_packs - start)
            elapsed = packs_seen - start
            if elapsed <= warm:
                initial = epoch_phase["initial_scale"]
                scale = initial + (1 - initial) * elapsed / warm
            else:
                progress = min(
                    1.0, (elapsed - warm) / max(1, target_packs - start - warm)
                )
                scale = 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
        for group, lr in zip(opt.param_groups, rates):
            group["lr"] = lr * scale
        net.visual.flow_time_counts.zero_()
        opt.zero_grad(set_to_none=True)
        inverse = None
        valid_patches = 0
        if a.audio_code_weight and counts[3]:
            width = net.sound.synthesis.out_features
            local_patches = sum(
                int(valid.reshape(-1, width).all(1).sum())
                for *_, valid in items
                if valid is not None
            )
            valid_patches = int(reduce_sum(torch.tensor(local_patches, device=device)))
            inverse = torch.linalg.pinv(net.sound.synthesis.weight.detach().float())
        totals = torch.zeros(6, device=device)
        layout_total = totals.new_zeros(())
        if "cell_weight" in signature:
            grid_mse = totals.new_zeros(())
        seen = 0
        audit_step = a.audit_every > 0 and (step == 1 or step % a.audit_every == 0)
        mix_stats = {}
        audit = torch.zeros(5, device=device)
        audited = False
        depth_trace = [] if a.attention_residuals and audit_step else None
        loaded = (
            stage_inputs(cpu_inputs, device)
            if cpu_inputs is not None
            else [None] * len(items)
        )
        proxy = None
        if cpu_inputs is None:
            loaded = link_sequence_history(
                items, [load_span(item, a.edge, device) for item in items]
            )
        if a.temporal:
            with torch.autocast("cuda", torch.bfloat16):
                with (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if a.offload_observed
                    else nullcontext()
                ):
                    tokens, types = zip(
                        *(
                            net.observed(item[0], x, wave, valid)
                            for item, (x, _, wave, valid) in zip(items, loaded)
                        )
                    )
                token_types = torch.cat(types)
                packed_hidden = net.trunk(
                    torch.cat(tokens), token_types, trace=depth_trace
                )
            # Backpropagate each large head immediately, then the full mixed trunk once.
            proxy = packed_hidden.detach().requires_grad_()
        conditions = []
        for item, inputs, chosen in zip(items, loaded, selections):
            kind, _, _, n, _, _ = item
            condition = None if proxy is None else proxy[seen : seen + n]
            audio_selection = chosen if a.shared_codec_sample else range(n)
            conditions.append(condition)
            values = span_losses(
                net,
                metric,
                item,
                chosen,
                counts,
                visual_samples,
                a.edge,
                device,
                a.seed + pack_id * a.length + seen,
                inputs,
                condition,
                inverse,
                valid_patches,
                audio_selection if a.audio_direct_weight else (),
                audio_samples,
                video_codec_loss=a.video_codec_loss,
                image_codec_loss=a.image_codec_loss,
                quality=quality,
                split_audio=a.cross_keep != 1,
                local_grid_scale=world if a.head_only_grid else None,
                endpoint_loss=a.endpoint_loss,
            )
            if audit_step and not audited and kind == "video" and item[-1].any():
                audit = measure_fusion_gradients(
                    torch.cat(
                        (
                            values[:3],
                            (values[3] + a.audio_code_weight * values[4])[None],
                        )
                    ),
                    a.audio_weight,
                    net.fusion.encode.weight if proxy is None else condition,
                )
                audited = True
            layout_term = 0.0
            if a.layout_weight and kind != "music":
                layout_term = net.visual.head.layout_loss * (n / max(1, sum(counts[:2])))
                del net.visual.head.layout_loss
                layout_total += layout_term.detach()
            # Sum globally normalized task means; gradient sync averages ranks.
            audio_loss = (
                values[3]
                + a.audio_code_weight * values[4]
                + a.audio_direct_weight * values[5]
            )
            (
                (
                    values[:2].sum()
                    + a.layout_weight * layout_term
                    + values[2] / a.codec_main_scale
                    + a.audio_weight * audio_loss
                )
                * world
            ).backward()
            totals += values.detach()
            if "cell_weight" in signature and kind != "music":
                grid_mse += net.visual.head.last_grid_mse * (n / max(1, sum(counts[:2])))
            seen += n
        if proxy is not None:
            if a.cross_keep == 1:
                packed_hidden.backward(proxy.grad)
            else:
                from cross_route import route

                parts = []
                for item, h, g in zip(
                    items,
                    conditions,
                    proxy.grad.split([i[3] for i in items]),
                    strict=True,
                ):
                    if item[0] == "music":
                        parts.append(g)
                    elif hasattr(h, "audio_grad"):
                        parts.append(h.audio_grad * (a.audio_weight * world))
                    else:
                        parts.append(torch.zeros_like(g))
                audio_grad = torch.cat(parts)
                if audit_step and a.modality_probe:
                    from modality_probe import probe

                    mix_stats = probe(net.trunk, packed_hidden, proxy.grad, audio_grad, token_types)
                route(net, packed_hidden, proxy.grad, audio_grad, a.cross_keep)
        assert seen == a.length
        # Direct RGB depends only on the visual codec. Undo its temporary
        # amplification here, before distributed averaging and clipping.
        if a.codec_main_scale != 1:
            for parameter in codec:
                if parameter.grad is not None:
                    parameter.grad.mul_(a.codec_main_scale)
        sync_gradients(params, device)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if audit_step and hasattr(net, "wave_head"):
            core = net.visual.head.core
            for key, module in (
                ("spatial", net.visual.head.writer),
                ("entry", core.entry),
                ("blocks", core.blocks),
                ("local", core.local),
                ("wave", net.wave_head),
            ):
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                if grads:
                    mix_stats[f"audit/{key}_grad"] = torch.linalg.vector_norm(
                        torch.stack([g.norm() for g in grads])
                    ).item()
        if a.modality_probe and step in (1, 2):
            watched = {f"layer{i}": layer.self_attn.o_proj.weight for i, layer in enumerate(net.trunk.body.layers)}
            watched.update(codec=net.visual.analysis, head=net.visual.head.core.patch.weight,
                           audio=net.sound.analysis.weight, reader=net.reader.proj.weight)
            before = {k: p.detach().clone() for k, p in watched.items()}
        opt.step()
        if wave_ema is not None:
            wave_ema.update(step)
        if a.modality_probe and step in (1, 2):
            for k, param in watched.items():
                mix_stats["mix/update_" + k] = float((param.detach() - before[k]).abs().max())
            del before
        flow_key = "train/grid_mse" if a.conditional_flow and not a.one_jump else "train/velocity"
        if getattr(getattr(net.visual, "head", None), "velocity_objective", False):
            flow_key = "train/weighted_grid_mse"
        if "cell_weight" in signature:
            flow_key = "train/grid_objective"
        result = dict(
            zip(
                (
                    flow_key,
                    "train/picture",
                    "train/codec",
                    "train/audio",
                    "train/audio_code_l1",
                    "train/audio_codec_l1",
                ),
                reduce_sum(totals).tolist(),
            )
        )
        if "cell_weight" in signature:
            result["train/grid_mse"] = float(reduce_sum(grid_mse))
            result["train/cell_penalty"] = result[flow_key] - result["train/grid_mse"]
        if a.layout_weight:
            result["train/layout_objective"] = float(reduce_sum(layout_total))
        result.update(quality.finish())
        result["train/loss"] = (
            result[flow_key]
            + result["train/picture"]
            + a.layout_weight * result.get("train/layout_objective", 0.0)
            + result["train/codec"]
            + a.audio_weight
            * (
                result["train/audio"]
                + a.audio_code_weight * result["train/audio_code_l1"]
                + a.audio_direct_weight * result["train/audio_codec_l1"]
            )
        )
        result.update(
            {
                "train/tokens": world * a.length,
                "train/epoch": packs_seen * a.length / packs.total,
                "train/images": counts[0],
                "train/video_blocks": counts[1],
                "train/music_blocks": counts[2],
                "train/av_blocks": counts[7],
                "train/valid_audio_samples": counts[3],
                "train/codec_samples": sample_n,
                "train/seconds": time.monotonic() - begin,
            }
        )
        elapsed = torch.tensor([result["train/seconds"], input_wait], device=device)
        if world > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        seconds, wait = elapsed.tolist()
        result.update(
            {
                "train/seconds": seconds,
                "train/positions_per_second": world * a.length / seconds,
                "train/max_input_wait_seconds": wait,
            }
        )
        if a.shared_codec_sample:
            for name, value in zip(
                ("image", "silent_video", "av", "music", "valid_audio_samples"),
                sample_counts,
            ):
                result["train/codec_selected_" + name] = value
        if depth_trace is not None:
            input_weights = depth_trace[-1][0, 0]
            masks = token_types[None] == torch.arange(4, device=device)[:, None]
            sums, positions = reduce_sum(
                torch.stack(((masks * input_weights).sum(-1), masks.sum(-1).float()))
            ).tolist()
            for name, total, count in zip(
                ("image", "silent_video", "av", "music"), sums, positions
            ):
                if count:
                    result[f"audit/depth_input_weight_{name}"] = total / count
        if a.temporal and net.trunk.scale is not None and audit_step:
            for i, value in enumerate(net.trunk.scale.detach().tolist(), 1):
                result[f"train/trunk_layer_{i}_scale"] = value
        if audit_step:
            audit_source = "time_output" if a.temporal else "fusion"
            visual, audio_norm, cosine, defined, spans = reduce_sum(audit).tolist()
            result["audit/av_spans"] = spans
            if spans:
                result[f"audit/{audit_source}_visual_grad_norm"] = visual / spans
                result[f"audit/{audit_source}_audio_grad_norm"] = audio_norm / spans
            if defined:
                result[f"audit/{audit_source}_grad_cosine"] = cosine / defined
        result.update(mix_stats)
        if a.one_jump or a.conditional_flow:
            zero, total = reduce_sum(net.visual.flow_time_counts.clone()).tolist()
            if total != sum(counts[:2]):
                raise RuntimeError(
                    "missing rollout times for visual training positions"
                )
            result.update(
                {
                    "train/visual_t_zero": zero,
                    "train/visual_t_positive": total - zero,
                    "train/visual_t_zero_fraction": zero / max(total, 1),
                }
            )
        for key, group in zip(("lr", "codec_lr", "audio_lr"), opt.param_groups):
            result["train/" + key] = group["lr"]
        save = step % a.eval_every == 0 or step in (last, a.stop_after)
        if save and rank == 0:
            result.update(score(net, packs, a, device))
            atomic_save(
                dict(
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    packs_seen=packs_seen,
                    config=signature,
                    **({"wave_ema": wave_ema.state_dict()} if wave_ema is not None else {}),
                ),
                ck,
            )
        record(step, result)
        if save and world > 1:
            dist.barrier()
    if pool:
        pool.shutdown(wait=True)
    if readers:
        readers.shutdown(wait=True)
    if run:
        swanlab.finish()
    if world > 1:
        dist.destroy_process_group()


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modality-probe", action="store_true",
                   help="Audit per-modality gradients in single-GPU Micro training.")
    p.add_argument("--layout-weight", type=float,
                   help="Supervise the expanded spatial grid before DiT.")
    p.add_argument("--head-only-grid", action="store_true",
                   help="Restrict auxiliary grid gradients to the visual head.")
    p.add_argument("--micro-checkpoint",type=Path)
    p.add_argument("--spatial-code", action="store_true")
    p.add_argument("--conditional-flow", action=argparse.BooleanOptionalAction,
                   help="Use the current noisy grid and aligned image projection for spatial runs")
    p.add_argument("--cross-keep", type=float)
    for kind in ("image", "music", "video"):
        p.add_argument("--" + kind, type=Path, action="append", required=True)
    for k, default in (
        ("image-repeat", 1),
        ("length", 128),
        ("span", 4),
        ("edge", 1024),
        ("steps", 10000),
        ("warmup", 128),
        ("eval-every", 64),
        ("eval-items", 2),
        ("audit-every", 64),
        ("seed", 1981),
    ):
        p.add_argument("--" + k, type=int, default=default)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--codec-lr", type=float, default=4e-5)
    p.add_argument("--audio-lr", type=float, default=1e-3)
    p.add_argument("--audio-direct-weight", type=float, default=None)
    p.add_argument("--audio-code-weight", type=float, default=0.0)
    p.add_argument("--audio-weight", type=float, default=1.0)
    p.add_argument("--read-workers", type=int, default=1)
    p.add_argument("--prefetch-packs", action="store_true")
    p.add_argument("--shuffle-sources", action="store_true")
    p.add_argument(
        "--one-jump",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train on a detached Euler jump from pure noise to the sampled time",
    )
    p.add_argument(
        "--endpoint-loss",
        choices=("picture", "rgb_mse"),
        help="Image and video DiT endpoint supervision",
    )
    p.add_argument("--image-codec-loss", choices=("picture", "rgb_mse"))
    p.add_argument(
        "--channels-last-repair",
        action="store_true",
        help="Use channels-last activations for neighborhood and RGB repair convolutions.",
    )
    p.add_argument(
        "--video-codec-loss",
        choices=("picture", "rgb_mse"),
        help="Loss for direct video codec reconstruction only",
    )
    p.add_argument(
        "--epochs",
        type=int,
        help="Total complete epochs, counting all previously consumed positions",
    )
    p.add_argument(
        "--resize-world",
        action="store_true",
        help="Resume by consumed packs across a world-size change",
    )
    p.add_argument("--memory-gib", type=float)
    p.add_argument(
        "--offload-observed",
        action="store_true",
        help="Keep observation encoder backward activations in pinned host memory.",
    )
    p.add_argument("--perceptual-cache", type=Path)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--trunk-residual-scale", type=float)
    p.add_argument(
        "--attention-residuals", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument(
        "--codec-main-scale",
        type=float,
        default=None,
        help="Weight of indirect gradients on visual codec parameters only",
    )
    p.add_argument(
        "--learned-av",
        action="store_true",
        help="Dense 4096 to 2048 AV fusion with full-width readers",
    )
    p.add_argument(
        "--structured-media",
        action="store_true",
        help="Experimental 2048-D spectral and spatial residual paths",
    )
    p.add_argument("--temporal", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wave-ema-decay", type=float,
                   help="Track a waveform head average for separate evaluation only")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        p.error("epochs must be positive")
    if (
        min(
            args.length,
            args.span,
            args.steps,
            args.warmup,
            args.eval_every,
            args.eval_items,
        )
        < 1
        or args.edge < 32
    ):
        p.error("invalid dimensions or update schedule")
    if any(
        not math.isfinite(x) or x <= 0
        for x in (args.lr, args.codec_lr, args.audio_lr, args.audio_weight)
    ):
        p.error("learning rates must be finite and positive")
    if args.trunk_residual_scale is not None and (
        not args.temporal or not math.isfinite(args.trunk_residual_scale)
    ):
        p.error("a finite trunk residual scale requires --temporal")
    if (
        not math.isfinite(args.audio_code_weight)
        or args.audio_code_weight < 0
        or (args.audio_code_weight and not args.temporal)
    ):
        p.error(
            "positive audio coefficient supervision requires the time trunk and a finite weight"
        )
    if args.read_workers < 1:
        p.error("read-workers must be positive")
    saved = {}
    if args.resume:
        header = torch.load(
            args.out / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True
        )
        saved = header["config"]
        del header
    if args.layout_weight is None:
        args.layout_weight = saved.get("layout_weight", 0.0)
    if args.layout_weight < 0 or not math.isfinite(args.layout_weight):
        p.error("layout-weight must be finite and nonnegative")
    if args.codec_main_scale is None:
        args.codec_main_scale = saved.get("codec_main_scale", 1.0)
    if not 0 < args.codec_main_scale <= 1:
        p.error("codec main gradient scale must be in (0,1]")
    args.learned_av = (
        args.learned_av or saved.get("structured_media") == "learned-av-v1"
    )
    args.spatial_code = args.spatial_code or saved.get("spatial_code", False)
    if args.conditional_flow is None:
        args.conditional_flow = bool(saved.get("conditional_flow")) if args.resume else args.spatial_code
    if args.conditional_flow and not args.spatial_code:
        p.error("--conditional-flow requires --spatial-code")
    args.learned_av = args.learned_av or args.spatial_code
    if args.cross_keep is None:
        args.cross_keep = saved.get("cross_keep", 0.1 if args.spatial_code else 1.0)
    if not 0 <= args.cross_keep <= 1 or (args.cross_keep != 1 and not args.learned_av):
        p.error("cross-keep must be in [0,1] and routing requires a learned AV encoder")
    if args.learned_av and args.structured_media:
        p.error("choose one media architecture")
    args.structured_media = (
        args.learned_av or args.structured_media or saved.get("structured_media", False)
    )
    if args.structured_media:
        if (
            not args.temporal
            or args.trunk_residual_scale is not None
            or args.audio_code_weight
            or (args.one_jump is False and not args.conditional_flow)
        ):
            p.error(
                "structured media requires --temporal, one-jump and no legacy coefficient or scalar residual option"
            )
        if args.one_jump is None:
            args.one_jump = saved.get("one_jump", False) if args.resume else True
    if args.one_jump is None:
        args.one_jump = saved.get("one_jump", False)
    if args.endpoint_loss is None:
        args.endpoint_loss = saved.get("endpoint_loss", "picture")
    if args.image_codec_loss is None:
        args.image_codec_loss = (
            saved.get("image_codec_loss", "picture") if args.resume else "rgb_mse"
        )
    if args.video_codec_loss is None:
        args.video_codec_loss = (
            saved.get("video_codec_loss", "picture") if args.resume else "rgb_mse"
        )
    args.shared_codec_sample = (
        not args.resume or saved.get("codec_sampling") == "one_in_eight_all_content"
    )
    if args.audio_direct_weight is None:
        args.audio_direct_weight = (
            saved.get("audio_direct_weight", 0.0) if args.resume else 1.0
        )
    if not math.isfinite(args.audio_direct_weight) or args.audio_direct_weight < 0:
        p.error("audio direct weight must be finite and nonnegative")
    if args.attention_residuals is None:
        args.attention_residuals = (
            saved.get("attention_residuals", False)
            if args.resume
            else (args.temporal and args.trunk_residual_scale is None)
        )
    if args.attention_residuals and (
        not args.temporal or args.trunk_residual_scale is not None
    ):
        p.error(
            "attention residuals require the time trunk without scalar residual scaling"
        )
    if args.micro_checkpoint and not (args.temporal and args.conditional_flow and not args.attention_residuals):
        p.error("Micro requires --temporal --spatial-code --conditional-flow --no-attention-residuals")
    if args.modality_probe and (not args.micro_checkpoint or args.cross_keep == 1
                                or args.audit_every < 1 or int(os.environ.get("WORLD_SIZE", 1)) != 1):
        p.error("--modality-probe requires single-GPU Micro, --cross-keep < 1 and --audit-every > 0")
    main(args)


if __name__ == "__main__":
    cli()
