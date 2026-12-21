"""Time frozen 4-block training examples on one GPU, excluding file IO."""

from pathlib import Path
import json
import time
import statistics
import torch
import trial as s
from spatial_flow_trial import TrialMedia


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.16)
    videos = []
    for row in json.load(open("../av-cross-512/sample.json"))["train"]:
        path = Path(row["file"])
        clip = s.read_video_window(path, 24, 4, 192, include_previous=False).cuda()
        wav, mask = [q.cuda() for q in s.aligned_audio(path, 24, 4)]
        videos.append((clip, wav, mask))
    result = {}
    for arm in "ABCD":
        net = TrialMedia(arm).cuda().eval()
        net.visual.decoder.channels_last_repair = True
        ck = torch.load(
            arm + "/checkpoint.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        net.load_state_dict(ck["model"])
        del ck
        result[arm] = {}
        for k in [1, 2, 4, 8, 16]:
            net.visual.head.steps = k
            times = []
            for j in range(12):
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.autocast("cuda", torch.bfloat16):
                    net(*videos[j % 4], 1981 + j % 4, sample=True)
                torch.cuda.synchronize()
                if j >= 4:
                    times.append(1000 * (time.perf_counter() - start) / 4)
            result[arm][k] = statistics.median(times)
        print(arm, result[arm], flush=True)
        del net
    Path("latency.json").write_text(json.dumps(result))


run()
