"""Expand a consolidated four-layer Q32 checkpoint to twelve independent layers."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from wispell.moe import register_moe

# Zero-based. Local blocks copy local experts, full blocks copy full experts.
SOURCE = (0, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3)


def grow(src, out):
    register_moe()
    cfg = AutoConfig.from_pretrained(src, local_files_only=True)
    assert (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.dense_prefix_layers,
        cfg.num_experts,
        cfg.num_expert_groups,
    ) == (4, 4096, 32, 8, 1, 20, 2)
    assert cfg.layer_types == ["sliding_attention"] * 3 + ["full_attention"]
    assert cfg.tie_word_embeddings
    model, info = AutoModelForCausalLM.from_pretrained(
        src,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert not any(info.values()), info
    cfg.num_hidden_layers = len(SOURCE)
    cfg.layer_types = [cfg.layer_types[i] for i in SOURCE]
    with torch.device("meta"):
        expanded = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    # Construct modules with new layer indices and independent attention caches.
    for i, j in enumerate(SOURCE):
        layer = expanded.model.layers[i]
        layer.load_state_dict(
            {k: v.clone() for k, v in model.model.layers[j].state_dict().items()},
            strict=True,
            assign=True,
        )
        assert layer.self_attn.layer_idx == i
    expanded.model.embed_tokens = model.model.embed_tokens
    expanded.model.norm = model.model.norm
    expanded.model.rotary_emb = model.model.rotary_emb
    expanded.tie_weights()
    assert expanded.lm_head.weight is expanded.model.embed_tokens.weight
    assert not any(p.is_meta for p in [*expanded.parameters(), *expanded.buffers()])
    out.mkdir(parents=True, exist_ok=False)
    expanded.save_pretrained(out, max_shard_size="8GB")
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, out / name)
    del expanded
    check, info = AutoModelForCausalLM.from_pretrained(
        out,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert not any(info.values()), info
    reference = model.state_dict()
    for k, v in check.state_dict().items():
        parts = k.split(".")
        if k.startswith("model.layers."):
            parts[2] = str(SOURCE[int(parts[2])])
        assert torch.equal(v, reference[".".join(parts)]), k
    assert check.lm_head.weight is check.model.embed_tokens.weight
    assert len({l.self_attn.q_proj.weight.data_ptr() for l in check.model.layers}) == 12
    meta = dict(
        source=src.name,
        layer_map_one_based=[i + 1 for i in SOURCE],
        params_total_active=check.parameter_counts(),
    )
    (out / "expansion.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    grow(**vars(p.parse_args()))
