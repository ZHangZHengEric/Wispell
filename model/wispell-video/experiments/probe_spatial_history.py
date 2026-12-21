"""Causal controls only. These checkpoints have no trained next-token predictor."""

import json
from pathlib import Path
import torch
import trial as s
from spatial_flow_trial import TrialMedia


@torch.inference_mode()
def run():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    rows = json.load(open("../av-cross-512/sample.json"))["train"]
    for arm in ("B", "D"):
        net = TrialMedia(arm).cuda().eval()
        net.visual.decoder.channels_last_repair = True
        ck = torch.load(
            arm + "/checkpoint.pt", mmap=True, map_location="cpu", weights_only=True
        )
        assert ck["step"] == 4096
        net.load_state_dict(ck["model"])
        del ck
        records = []
        for i, row in enumerate(rows):
            path = Path(row["file"])
            x = s.read_video_window(path, 24, 4, 192, include_previous=False).cuda()
            wave, mask = [v.cuda() for v in s.aligned_audio(path, 24, 4)]
            gt = s.rgb(x[-1:])
            prev = s.rgb(x[-2:-1, -1:].expand(-1, 4, -1, -1, -1).contiguous())
            with torch.autocast("cuda", torch.bfloat16):
                past = net.trunk(
                    *net.observed("video", x[:-1], wave[:, :12000], mask[:, :12000])
                )
                true = net.trunk(*net.observed("video", x, wave, mask))
                prefix = s.patch_means(x[:-1])
                stub = x[-2:].clone()
                stub[-1].zero_()
                dummy = torch.zeros_like(wave[:, :4000])

                def predict(code, seed=1981, net=net):
                    # Mask declares audio presence only. No samples from the target block.
                    return (
                        net(
                            stub,
                            dummy,
                            torch.ones_like(dummy, dtype=torch.bool),
                            seed + i,
                            sample=True,
                            block_condition=code,
                            spatial_prefix=prefix,
                        )[1]
                        .float()
                        .clamp(0, 1)
                    )

                real = predict(true[-1:])
                hold = predict(past[-1:])
                change = predict(past[-1:], 123456)
                zero = predict(torch.zeros_like(past[-1:]))
                handle = net.visual.head.core.register_forward_hook(
                    lambda m, a, o: torch.zeros_like(o)
                )
                base = predict(true[-1:])
                handle.remove()

            def mse(y):
                return float((y - gt).square().sum())

            records.append(
                [
                    gt.numel(),
                    mse(real),
                    mse(base),
                    mse(hold),
                    mse(zero),
                    mse(prev),
                    float((hold - change).square().sum()),
                ]
            )
        n, *e = map(sum, zip(*records))
        print(
            arm,
            [round(float(10 * torch.tensor(n / t).log10()), 3) for t in e[:-1]],
            round(255 * (e[-1] / n) ** 0.5, 3),
        )
        Path(arm + "/probe.json").write_text(json.dumps(records))
        del net


run()
