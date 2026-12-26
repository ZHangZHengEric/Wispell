"""Dual-history supervision and matched free-running evaluation."""
import torch

BRANCHES = ("local", "context")
TERMS = ("det_mse", "det_mel", "flow_mse", "flow_mel")


def dual_loss(ddp, codec, mel, z, keep, t, eps, seg, ref, valid, weight, totals):
    # Exactly a quarter of each sequence for each Flow path, without overlap.
    order = torch.rand_like(t).argsort(dim=1)
    positions = order[:, :t.size(1)//2].chunk(2, dim=1)
    with torch.autocast("cuda", torch.bfloat16):
        ids, direct, flow = ddp(z, keep, t, eps, seg, flow_indices=positions)
        preds = torch.cat([*direct, flow[0][1], flow[1][1]], 1)
        wave = codec.decode(codec.stats.restore(preds.reshape(-1, 1, 32, 128)))[0]
    rows = torch.arange(len(z), device=z.device)[:, None]
    refs = torch.cat([ref, ref, *(ref[rows, p] for p in positions)], 1)
    n = z.size(1)
    spec = mel(wave, refs.reshape(-1, 4000)).view(len(z), -1).split([n, n, n//4, n//4], 1)
    errors = [(y - z).square().mean((-1, -2)) for y in direct]
    loss = 0.
    for i, pos in enumerate(positions):
        ix = (rows, pos)
        # Each branch contributes its mean times 1/2. Inverse sampling
        # probability 4 for Flow. Padded rows never enter the objectives.
        loss = loss + 0.5 * ((errors[i] + weight * spec[i]) * valid).sum()
        loss = loss + 2 * ((flow[i][0] + weight * spec[i+2]) * valid[ix]).sum()
        with torch.no_grad():
            for j, (k, mask, mse, spectral) in enumerate((
                (keep, valid, errors[i], spec[i]),
                (keep[ix], valid[ix], flow[i][0], spec[i+2]),
            )):
                src = torch.stack((mask.float(), mse * mask, spectral * mask), -1)
                totals[i,j].index_add_(0, k.flatten()-1, src.reshape(-1, 3))
    return loss, ids


@torch.no_grad()
def accumulate_observed(totals, keep, valid, segment, direct, mse, spectral, target=None):
    """Group actual single-path terms. Segment IDs increase at each reset."""
    context = torch.zeros_like(valid)
    context[:, 1:] = (segment[:, 1:] == segment[:, :-1]) & valid[:, :-1]
    slots = totals.size(2)
    index = ((context.long() * 2 + (~direct).long()) * slots + keep - 1)
    terms = [torch.ones_like(mse), mse, spectral]
    if target is not None:
        energy = target.float().square().mean((-1, -2))
        terms.append(mse.float() / (energy + 1e-6))
    values = torch.stack(terms, -1).float()
    values.masked_fill_(~valid[...,None], 0)
    totals.view(-1,len(terms)).index_add_(0,index.flatten(),values.reshape(-1,len(terms)))


def summarize(totals, weight):
    # [history, path, prefix length, count/mse sum/mel sum]
    agg = totals.sum((0, 2))
    means = agg[:, 1:] / agg[:, :1].clamp_min(1)
    out = dict(zip(TERMS, means.flatten().tolist()))
    out["loss"] = out["det_mse"] + out["flow_mse"] + weight*(out["det_mel"]+out["flow_mel"])
    return {"train/"+k:v for k,v in out.items()}


def by_prefix(totals):
    result = {}
    for i, name in enumerate(BRANCHES):
        for j, path in enumerate(("det", "flow")):
            count = totals[i,j,:,0]
            result[name+"_"+path+"_count"] = count.long().tolist()
            for col, metric in enumerate(("mse", "mel", "nmse")[:totals.size(-1)-1], 1):
                values = (totals[i,j,:,col] / count.clamp_min(1)).tolist()
                result[name+"_"+path+"_"+metric] = [
                    value if num else None for num, value in zip(count.tolist(), values)]
    return result


@torch.no_grad()
def evaluate(m, codec, mel, z, x, rates, root=None, step=None):
    import soundfile as sf
    ids = m.encode(z)
    noise = torch.randn(z.shape, device=z.device,
                        generator=torch.Generator(device=z.device).manual_seed(71))
    metrics = {}
    if root is not None:
        out = root / f"sweep-{step}"
        out.mkdir(exist_ok=True)
    for mode, steps in (("direct", 0), ("flow1", 1), ("flow8", 8)):
        for k in rates:
            for kind in BRANCHES:
                if z.is_cuda:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                if kind == "context":
                    y = m.decode(ids[..., :k], steps, noise)
                else:
                    keep = torch.full_like(ids[...,0], k)
                    # No past latent or past codes. Same precomputed encoder IDs.
                    y = m.sample_latent(noise, m.encoder.fsq.unpack(ids), keep,
                                        None, None, ids, steps)
                w = codec.decode(codec.stats.restore(y))[0]
                if z.is_cuda:
                    end.record()
                    end.synchronize()
                key = f"{kind}_{mode}"
                if z.is_cuda:
                    metrics[f"speed/{key}_{k}"] = start.elapsed_time(end) / keep.numel()
                snr = 10*torch.log10(x.square().sum(1)/(w-x).square().sum(1).clamp_min(1e-10))
                metrics[f"snr/{key}_{k}"] = snr.mean().item()
                metrics[f"mel/{key}_{k}"] = mel(w,x).mean().item()
                if root is not None:
                    for j, audio in enumerate(w.cpu().numpy(),1):
                        sf.write(out / f"{j}-{key}-{k}.wav", audio, 24000, subtype="FLOAT")
    return metrics
