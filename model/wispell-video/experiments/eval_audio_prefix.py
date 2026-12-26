"""Compare frozen-codec reconstructions on matched full songs and noise."""
import argparse
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import torch
from train_audio_flow import MultiMel, AudioFlowTokenizer, ContinuousAudioCodec
from wispell_video.causal_audio import CausalAudioTokenizer


def decode_batch(m, ids, counts, noise, steps=8, start=0.):
    """Batched prefix sweep. Each row gets only its own generated history."""
    if not isinstance(m, CausalAudioTokenizer):
        if start != 0:
            raise ValueError("shifted starts only implemented for causal tokenizer")
        return torch.cat([m.decode(ids[i:i+1, :, :k], steps, noise[i:i+1])
                          for i, k in enumerate(counts.tolist())])
    direct_cache = [] if m.direct_same_layer else None
    frames = []
    memory = noise.new_zeros(len(ids), 0, 32, m.memory_dim)
    keep = counts[:, None]
    for i in range(ids.size(1)):
        prefix = ids[:, i:i+1]
        q = m.encoder.fsq.unpack(prefix)
        x = noise[:, i:i+1]
        mem = torch.cat([memory, noise.new_zeros(len(ids), 1, 32, m.memory_dim)], 1)
        seg = ids.new_zeros(mem.shape[:2])
        x = m.sample_latent(x, q, keep, mem, seg, prefix, steps, start, direct_cache=direct_cache)
        mem[:, -1:] = m.memory(x, q, keep)
        memory = mem[:, -m.history_blocks:]
        frames.append(x)
    return torch.cat(frames, 1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("checkpoints", nargs="+")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    waves = []
    for i in range(1,4):
        wave, sr = sf.read(a.refs / f"{i}-ref.wav", dtype="float32")
        assert sr == 24000 and wave.ndim == 1 and len(wave) % 4000 == 0
        waves.append(wave)
    x = torch.tensor(np.stack(waves), device="cuda")
    c = ContinuousAudioCodec()
    c.load_state_dict(torch.load(a.codec, map_location="cpu", weights_only=True)["model"])
    c.cuda().eval()
    z = c.stats.normalize(c.encode(x)[0])
    mel = MultiMel().cuda()
    reference = x - x.mean(-1, keepdim=True)
    def measure(w):
        centered = w - w.mean(-1, keepdim=True)
        projection = reference * ((reference * centered).sum(-1, keepdim=True) /
                                  reference.square().sum(-1, keepdim=True).clamp_min(1e-10))
        def db(a,b):
            return 10 * torch.log10(a.square().sum(-1)/b.square().sum(-1).clamp_min(1e-10))
        return torch.stack((db(x,w-x),db(projection,centered-projection),
                            mel(w,x), w.norm(dim=-1)/x.norm(dim=-1)), -1)
    def save(name,w):
        for i,y in enumerate(w.cpu().numpy(),1):
            sf.write(a.out/f"{i}-{name}.wav",y,24000, subtype="FLOAT")
    save("ref",x)
    direct = c.decode(c.stats.restore(z))[0]
    save("codec",direct)
    print("codec",measure(direct).mean(0).tolist())
    for spec in a.checkpoints:
        name,path = spec.split("=",1)
        ck = torch.load(path,map_location="cpu",weights_only=True)
        embed = "flow.id_embedding.weight" in ck["model"]
        seq = ck["config"].get("sequence", 1)
        residual = ck["config"].get("residual64", False)
        m = (CausalAudioTokenizer(seq, embed, residual or "deterministic_marker" in ck["model"],
                                  slots=64 if residual else 32, residual=residual,
                                  residual_scale=ck["config"].get("residual_scale", "none"),
                                  history_blocks=ck["config"].get("history_blocks"),
                                  direct_same_layer=ck["config"].get("direct_same_layer", False),
                                  flow_qk_norm=ck["config"].get("flow_qk_norm", False),
                                  flow_shape=ck["config"].get("flow_shape"),
                                  large120=ck["config"].get("large120", False),
                                  isolate_flow=ck["config"].get("isolate_flow", False))
             if seq > 1 else AudioFlowTokenizer(embed))
        m.load_state_dict(ck["model"])
        m.cuda().eval()
        ids = m.encode(z)
        results = dict(step=ck["step"], columns=["snr","si_snr","log_mel","rms_ratio"])
        rates = list(range(1, 65 if residual else 33)) if a.sweep else ck["config"].get("rates", [4, 8, 16, 32])
        if seq > 1:
            noises = torch.cat([torch.randn(z.shape, device="cuda",
                                generator=torch.Generator(device="cuda").manual_seed(seed))
                                for seed in (71, 72, 73)])
            for start in range(0, len(rates), 8):
                ks = rates[start:start+8]
                counts = ids.new_tensor(ks).repeat_interleave(len(noises))
                samples = decode_batch(m, ids.repeat(3*len(ks),1,1), counts,
                                       noises.repeat(len(ks),1,1,1))
                for k, latent in zip(ks, samples.chunk(len(ks))):
                    w = c.decode(c.stats.restore(latent))[0]
                    if k in (1,2,4,8,16,32,64):
                        save(f"{name}-{k}", w[:len(x)])
                    metrics = torch.stack([measure(row) for row in w.chunk(3)])
                    results[k] = metrics.tolist()
                    print(name, ck["step"], k, *[round(float(v),4) for v in metrics.mean((0,1))])
        for k in (rates if seq == 1 else []):
            stats = []
            for seed in (71,72,73):
                noise = torch.randn(z.shape,device="cuda",generator=torch.Generator(device="cuda").manual_seed(seed))
                w = c.decode(c.stats.restore(m.decode(ids[...,:k],8,noise)))[0]
                if seed==71:
                    save(f"{name}-{k}",w)
                stats.append(measure(w))
            results[k] = torch.stack(stats).tolist()
            print(name,ck["step"],k,*[round(float(v),4) for v in torch.stack(stats).mean((0,1))])
        (a.out/f"{name}.json").write_text(json.dumps(results))
        del ck,m


if __name__=="__main__":
    main()
