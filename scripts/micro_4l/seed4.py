from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForCausalLM
from wispell.moe import register_moe
register_moe()
cfg=AutoConfig.from_pretrained('init',local_files_only=True)
assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.dense_prefix_layers,cfg.num_attention_heads)==(4,4096,1,32)
assert len(cfg.layer_types)==4 and cfg.tie_word_embeddings
assert not list(Path('init').glob('*.safetensors'))
torch.manual_seed(61215)
net=AutoModelForCausalLM.from_config(cfg,attn_implementation='sdpa',dtype=torch.float32)
net.tie_weights()
e=net.get_input_embeddings().weight
assert e is net.get_output_embeddings().weight
assert all(torch.isfinite(t).all() for t in net.parameters())
for t in net.parameters():
 if t.ndim==2 and 4096 in t.shape:
    parts=t.chunk(8,dim=tuple(t.shape).index(4096))
    assert all(not torch.equal(a,b) for i,a in enumerate(parts) for b in parts[i+1:])
print('random seed 61215, params',sum(t.numel() for t in net.parameters()),'tied embeddings std',e.detach().std().item(),cfg.layer_types)
net.save_pretrained('init')
Path("init.ready").write_text('random seed 61215, no source weights\n')
