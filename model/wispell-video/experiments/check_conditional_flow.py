"""Integration checks against saved aligned-image studies. Run in an isolated directory."""

import os
from pathlib import Path
import torch
from conditional_media import ConditionalMedia
from aligned_image_trial import AlignedMedia


def check(root):
    torch.set_num_threads(1)
    torch.manual_seed(1981)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.33)
    ck = torch.load(
        root / "E256/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True
    )
    image = torch.randint(256, (1, 128, 128, 3), device="cuda", dtype=torch.uint8)
    clip = torch.randint(256, (3, 4, 112, 192, 3), device="cuda", dtype=torch.uint8)
    wave = torch.zeros(1, 8000, device="cuda")
    valid = torch.zeros_like(wave, dtype=torch.bool)
    for legacy in (True, False):
        net = (AlignedMedia("E") if legacy else ConditionalMedia()).cuda().eval()
        net.load_state_dict(ck["model"], strict=True)
        v = net.visual
        seen = []

        def capture(_, args):
            seen.append(args[1].detach().clone())

        handle = v.head.core.register_forward_pre_hook(capture)

        def run(seed, video, sample):
            seen.clear()
            if video:
                return net(clip, wave, valid, seed, sample=sample)[:2]
            return net.reconstruct_image(
                image,
                sample=sample,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )

        for video in [False, True]:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                y = run(21, video, True)[1]
                assert len(seen) == 2
                first = seen[0]
                y2 = run(22, video, True)[1]
                delta = (first - seen[0]).float().square().mean().sqrt().item()
                change = (y - y2).float().square().mean().sqrt().item() * 255
                print(
                    dict(
                        legacy=legacy, video=video, first_delta=delta, rgb_delta=change
                    ),
                    flush=True,
                )
                if legacy:
                    assert delta < 1e-5
                    continue
                expected = (
                    torch.randn(
                        first[:1].shape,
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(22),
                    )
                    * 0.08
                )
                torch.testing.assert_close(seen[0][:1], expected, atol=0, rtol=0)
                assert 0.10 < delta < 0.13 and change > 0
                assert torch.equal(y2, run(22, video, True)[1])
                v.head.steps = 8
                assert torch.isfinite(run(22, video, True)[1]).all() and len(seen) == 8
                v.head.steps = 2
            for jump in (True, False):
                net.zero_grad(set_to_none=True)
                v.train_one_jump = jump
                with torch.autocast("cuda", torch.bfloat16):
                    loss, pred = run(23, video, False)
                    loss = loss + pred.float().abs().mean()
                loss.backward()
                assert len(seen) == 1 + int(jump)
                for param in (
                    v.head.core.patch.weight,
                    v.analysis,
                    net.reader.proj.weight if video else net.reader.image_in.weight,
                ):
                    assert (
                        param.grad is not None
                        and torch.isfinite(param.grad).all()
                        and param.grad.norm() > 0
                    )
                print("backward", video, jump, loss.detach().item(), flush=True)
        handle.remove()
        del net, v


if __name__ == "__main__":
    check(Path(os.getenv("FLOW_ROOT", "..")))
