"""No extra model forwards. Pool errors before conversion to dB."""

import math
from collections import deque
import torch
import torch.distributed as dist

KEYS = (
    "image/dit_psnr",
    "image/codec_psnr",
    "video/dit_psnr",
    "video/codec_psnr",
    "music/snr",
    "music/codec_snr",
    "video/snr",
    "video/codec_snr",
)


class MixedQuality:
    def __init__(self, device, window=64):
        self.stats = torch.zeros(len(KEYS), 3, device=device, dtype=torch.float64)
        self.window = deque(maxlen=window)

    @torch.no_grad()
    def picture(self, kind, pred, target, codec=False):
        row = self.stats[(2 if kind == "video" else 0) + int(codec)]
        row[0].add_((pred.float().clamp(0, 1) - target).square().sum())
        row[1].add_(target.numel())
        row[2].add_(target.shape[0] // (4 if kind == "video" else 1))

    @torch.no_grad()
    def audio(self, kind, pred, target, valid, codec=False):
        row = self.stats[(6 if kind == "video" else 4) + int(codec)]
        row[0].add_((pred.float() - target).square().masked_fill(~valid, 0).sum())
        row[1].add_(target.square().masked_fill(~valid, 0).sum())
        row[2].add_(valid.sum())

    @staticmethod
    def values(rows, prefix):
        result = {}
        for key, (error, power, count) in zip(KEYS, rows.tolist()):
            if count:
                result[
                    prefix + key + ("_samples" if not key.endswith("psnr") else "_tokens")
                ] = int(count)
                if power > 0:
                    result[prefix + key] = 10 * math.log10(power / max(1e-15, error))
        return result

    def finish(self):
        if dist.is_initialized():
            dist.all_reduce(self.stats)
        current = self.stats.cpu().clone()
        self.stats.zero_()
        self.window.append(current)
        return {
            **self.values(current, "train/"),
            **self.values(
                torch.stack(list(self.window)).sum(0), f"train{self.window.maxlen}/"
            ),
        }


def instrument(s):
    """Apply to the frozen four-GPU script; fail if the trainer changes."""

    def edit(a, b):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, b)

    edit(
        "):\n    kind, row, start, n, wave, valid = item\n    flow =",
        "    quality=None,\n):\n    kind, row, start, n, wave, valid = item\n    flow =",
    )
    edit(
        "            target = rgb(frames)",
        "            target = rgb(frames)\n            if quality is not None: quality.picture(kind,rec,target,True)",
    )
    edit(
        "    if sound is not None:\n        audio = audio_terms",
        """    if quality is not None and kind != "music":
        quality.picture(kind,pred,gt)
        if kind=="image" and selected: quality.picture(kind,outputs[2],gt,True)
    if sound is not None:
        if quality is not None: quality.audio(kind,sound,wave,valid)
        audio = audio_terms""",
    )
    edit(
        "            recon = direct_audio_waveform(net.sound, w, mask)",
        "            recon = direct_audio_waveform(net.sound, w, mask)\n            if quality is not None: quality.audio(kind,recon,w,mask,True)",
    )
    edit(
        "    def record(step, result):",
        "    from mixed_quality import MixedQuality\n    quality=MixedQuality(device)\n    def record(step, result):",
    )
    edit(
        "image_codec_loss=a.image_codec_loss,",
        "image_codec_loss=a.image_codec_loss, quality=quality,",
    )
    edit(
        '        result["train/loss"] = (',
        '        result.update(quality.finish())\n        result["train/loss"] = (',
    )
    edit(
        'out[f"{part}/{kind}/{key}"]',
        "out[f\"{part if part != 'train' else 'fixed_train'}/{kind}/{key}\"]",
    )
    return s
