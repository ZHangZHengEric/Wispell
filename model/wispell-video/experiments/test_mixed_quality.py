import math
import torch
import torch.distributed as dist
from mixed_quality import MixedQuality


def test_pooled_and_missing():
    meter = MixedQuality("cpu", 2)
    y = torch.full((1, 3, 2, 2), 0.5, requires_grad=True)
    meter.picture("image", y, torch.zeros_like(y))
    one = meter.finish()
    assert "train/image/codec_psnr" not in one
    assert "train/video/dit_psnr" not in one
    large = torch.ones((1, 3, 4, 4))
    meter.picture("image", large, torch.zeros_like(large))
    meter.picture("image", large, torch.zeros_like(large), True)
    two = meter.finish()
    assert abs(two["train2/image/dit_psnr"] - 10 * math.log10(60 / 51)) < 1e-6
    assert two["train/image/codec_psnr_tokens"] == 1
    assert meter.finish()["train2/image/dit_psnr"] == 0
    assert not meter.finish() and y.grad is None


def test_audio_mask():
    meter = MixedQuality("cpu")
    v = torch.tensor([[True, False]])
    for kind in ("video", "music"):
        for direct in (False, True):
            meter.audio(
                kind, torch.tensor([[0.5, 200.0]]), torch.ones((1, 2)), v, direct
            )
    result = meter.finish()
    for name in ("video", "music"):
        for label in ("codec_snr", "snr"):
            key = f"train/{name}/{label}"
            assert abs(result[key] - 10 * math.log10(4)) < 1e-6
            assert result[key + "_samples"] == 1


def worker(rank, path):
    dist.init_process_group(
        "gloo", init_method="file://" + path, world_size=2, rank=rank
    )
    meter = MixedQuality("cpu")
    x = torch.ones((4, 3, 3, 3))
    meter.picture("video", x * rank, x)
    if rank == 0:
        meter.picture("video", x * 0.5, x, True)
    d = meter.finish()
    assert (
        d["train/video/dit_psnr_tokens"] == 2
        and d["train/video/codec_psnr_tokens"] == 1
    )
    assert abs(d["train/video/dit_psnr"] - 10 * math.log10(2)) < 1e-6
    dist.destroy_process_group()


if __name__ == "__main__":
    import tempfile

    test_pooled_and_missing()
    test_audio_mask()
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(worker, args=(tmp + "/init",), nprocs=2)
    print("pass")
