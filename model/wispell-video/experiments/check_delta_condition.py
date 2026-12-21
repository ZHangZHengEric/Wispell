"""Same-checkpoint intervention on the three transmitted difference groups."""
from pathlib import Path
import json
import torch
from four_frame_delta import DeltaMedia, plane_indices
from evaluate_four_frame_delta import metrics
from render_media_av import read_video_window, aligned_audio
from train_joint_velocity import rgb


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    path = Path(json.load(open("sample.json"))["train"][0]["file"])
    x = read_video_window(path, 52, 18, 192, include_previous=False).cuda()
    w, m = (t.cuda() for t in aligned_audio(path, 52, 18))
    ck = torch.load("B/checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)
    assert ck["step"] == 512
    net = DeltaMedia().eval().cuda()
    net.load_state_dict(ck["model"])
    net.visual.decoder.channels_last_repair = True
    gt = rgb(x[1:])[4:]
    group = plane_indices().repeat_interleave(84)[:2048].cuda() // 256
    with torch.autocast("cuda", torch.bfloat16):
        observed, kinds = net.observed("video", x, w, m)
        result = {}
        for mode in ("original", "zero", "reverse"):
            token = observed.clone()
            if mode == "zero":
                token[:, group > 0] = 0
            if mode == "reverse":
                for j in range(1, 4):
                    token[:, group == j] = -observed[:, group == 4 - j]
            h = net.trunk(token, kinds)
            pred = net(x, w, m, 701123, sample=True, block_condition=h)[1][4:].float()
            result[mode] = metrics(pred, gt)
    print(json.dumps(result))
    Path("switch.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
