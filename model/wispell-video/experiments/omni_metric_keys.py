"""Stable SwanLab keys for Omni V2 batch reconstruction, including legacy logs."""

MODALITIES = {"silent": "video", "av": "video_audio", "music": "audio"}
LABELS = {"snr": "audio_snr", "codec_snr": "codec_audio_snr"}


def metric_key(key):
    parts = key.split("/")
    if len(parts) != 3 or parts[0] not in ("train_eval", "train_jump"):
        return key
    _, kind, label = parts
    return f"train_eval/{MODALITIES.get(kind, kind)}/{LABELS.get(label, label)}"



def compact_audio_rms(metrics):
    """Convert legacy paired waveform RMS fields for the live SwanLab relay."""
    out = {}
    for key, value in metrics.items():
        if key.endswith("audio_original_rms"):
            prefix = key.removesuffix("_original_rms")
            pred = metrics.get(prefix + "_reconstructed_rms")
            if value > 0 and pred is not None:
                out[prefix + "_rms_ratio"] = pred / value
        elif not key.endswith("audio_reconstructed_rms"):
            out[key] = value
    return out
