import torch
import time
from wispell_video.causal_audio import CausalAudioTokenizer

torch.manual_seed(41)
for n in (16, 32, 64, 128):
    m = CausalAudioTokenizer(n).cuda()
    opt = torch.optim.AdamW(m.parameters(), fused=True)
    shape = (512 // n, n)
    z = torch.randn(*shape, 32, 128, device="cuda")
    seg = torch.zeros(shape, device="cuda", dtype=torch.long)
    keep = torch.randint(4, 33, shape, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            tic = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            err, _ = m(
                z, keep, torch.rand(shape, device="cuda"), torch.randn_like(z), seg
            )
        err.mean().backward()
        opt.step()
    torch.cuda.synchronize()
    print(
        n,
        round(10240 / (time.perf_counter() - tic)),
        torch.cuda.max_memory_allocated() / 2**30,
        err.mean().item(),
        sum(p.numel() for p in m.parameters()),
    )
    del m, opt, err
