"""Paired endpoint ablation, same media and fixed noise. No optimizer."""
import json
from pathlib import Path
import torch
import train_mixed_reconstruction as tr
from conditional_media import ConditionalMedia


@torch.inference_mode()
def main():
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.backends.mha.set_fastpath_enabled(False)
    args = json.loads(Path("args.json").read_text())
    manifests = [(k[2:], Path(args[i+1])) for i,k in enumerate(args)
                 if k in ("--image", "--video", "--music")]
    packs = tr.MediaPacks(manifests,128,4,1981,8)
    ck = torch.load("run/checkpoint.pt",map_location="cpu",mmap=True,weights_only=True)
    net = ConditionalMedia().eval()
    net.load_state_dict(ck["model"])
    net.to(device)
    head = net.visual.head
    original = head.endpoint
    for kind, count in (("image",64), ("video",8)):
        rows = packs.grouped[kind]["train"]
        bases = []
        stats = torch.zeros(3, device=device, dtype=torch.float64)
        for scale in (0,1):
            head.endpoint = original if scale else lambda prepared, state, t: prepared[1].float()
            sums = torch.zeros(2,device=device)
            n = 0
            for j in range(count):
                row = rows[j*len(rows)//count]
                seed = 1981+j
                if kind=="image":
                    x,refs=tr.visual_input(row,192,device)
                    with torch.autocast("cuda",torch.bfloat16):
                        rec,pred=net.reconstruct_image(x,sample=True,references=refs,
                            generator=torch.Generator(device=device).manual_seed(seed))
                    frames=x[:,None]
                else:
                    frames,_,_,rec,pred,_=next(tr.video_batches(net,row,192,4,seed,device,sequence_length=128))
                gt=tr.rgb(frames)
                for i,y in enumerate((rec,pred)):
                    sums[i]+=(y.float().clamp(0,1)-gt).square().sum()
                y = pred.float().clamp(0,1)
                if not scale:
                    bases.append(y.cpu())
                else:
                    base = bases[j].to(device)
                    error, delta = gt - base, y - base
                    stats += torch.stack((error.square().sum(), delta.square().sum(),
                                          (error * delta).sum()))
                n+=gt.numel()
            print(ck["step"],kind,count,scale,(-10*torch.log10(sums/n)).tolist(),flush=True)

        e, d, dot = stats.tolist()
        print(kind, dict(error_rms_255=255*(e/n)**0.5, correction_rms_255=255*(d/n)**0.5,
                         cosine=dot/(e*d)**0.5 if e*d else None,
                         mse_reduction=(2*dot-d)/e if e else None), flush=True)


if __name__ == "__main__":
    main()
