"""Width expansion and optional dense prefix initialization for Wispell Micro. CPU verification unless --output is set."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from wispell.moe import WispellMoeConfig, register_moe


@torch.no_grad()
def widen(source, config, seed=44):
    old = source.config
    if not isinstance(config, WispellMoeConfig) or not isinstance(old, WispellMoeConfig):
        raise ValueError("Expected two Wispell MoE configurations")
    for field in (
        "vocab_size",
        "num_hidden_layers",
        "head_dim",
        "num_experts",
        "num_expert_groups",
        "intermediate_size",
        "layer_types",
        "sliding_window",
        "rope_theta",
        "rope_scaling",
        "rms_norm_eps",
        "router_bias_update_rate",
        "attention_bias",
        "hidden_act",
        "tie_word_embeddings",
        "max_position_embeddings",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    ):
        if getattr(config, field) != getattr(old, field):
            raise ValueError(f"Incompatible {field}")
    k, r = divmod(config.hidden_size, old.hidden_size)
    convert = config.dense_prefix_layers > old.dense_prefix_layers
    if config.dense_prefix_layers < old.dense_prefix_layers:
        raise ValueError("Cannot recover routed experts from a dense prefix")
    # An expanded checkpoint can have repeated GQA groups. Only collapse
    # exact copies, never prune independently trained heads.
    copies, remainder = divmod(k * old.num_attention_heads, config.num_attention_heads)
    if (remainder or not copies or
            copies * config.num_key_value_heads != k * old.num_key_value_heads):
        raise ValueError("Incompatible GQA head counts")
    if r or k < (1 if convert or copies > 1 else 2) or not config.tie_word_embeddings or config.attention_bias:
        raise ValueError(
            "Requires integer widening, tied embeddings and bias-free attention"
        )
    with torch.device("meta"):
        target = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    rng = torch.Generator().manual_seed(seed)
    weights = {}
    for key, x in source.state_dict().items():
        if key == "lm_head.weight":
            continue
        if k == 1:
            y = x
        elif key == "model.embed_tokens.weight":
            y = x.repeat(1, k)
        elif key == "model.norm.weight":
            # Compensate the tied output projection's k identical input slices.
            y = x.repeat(k) / k
        elif key.endswith(
            ("input_layernorm.weight", "post_attention_layernorm.weight")
        ):
            y = x.repeat(k)
        elif key.endswith(
            ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")
        ):
            y = x.repeat(k, k) / k
        elif key.endswith("down_proj.weight"):
            y = x.repeat(k, 1)
        elif key.endswith(("gate_proj.weight", "up_proj.weight")):
            # Opposite perturbations preserve the slice sum and break replica symmetry.
            y = x.repeat(1, k) / k
            delta = torch.randn(x.shape, generator=rng) * (0.001 / old.hidden_size**0.5)
            y[:, : old.hidden_size] += delta
            y[:, -old.hidden_size :] -= delta
            # A widening factor above three leaves multiple middle copies identical.
            # Give each middle pair its own zero-sum perturbation. At odd factors,
            # one unperturbed block remains unique.
            blocks = y.split(old.hidden_size, dim=1)
            if k > 3:
                scale = (0.03 / k * x.float().square().mean().sqrt()).clamp_min(
                    0.001 / old.hidden_size**0.5
                )
                for left in range(1, k - 2, 2):
                    noise = torch.randn(x.shape, generator=rng) * scale
                    blocks[left].add_(noise)
                    blocks[left + 1].sub_(noise)
        elif key.endswith("mlp.gate.weight"):
            y = x.repeat(1, k) / k
        elif key.endswith(("q_norm.weight", "k_norm.weight", "expert_bias_steps")):
            y = x.clone()
        else:
            raise ValueError(f"Unexpected tensor {key}")
        if copies > 1 and ".self_attn." in key and key.endswith("_proj.weight"):
            output = key.endswith("o_proj.weight")
            parts = y.chunk(copies, dim=1 if output else 0)
            if any(not torch.equal(parts[0], part) for part in parts[1:]):
                raise ValueError(f"Cannot fold distinct attention heads in {key}")
            y = parts[0] * copies if output else parts[0].clone()
        weights[key] = y
    # Merge within each group, then restore the original SwiGLU width.
    group_size = config.num_experts // config.num_expert_groups
    for i in range(old.dense_prefix_layers, config.dense_prefix_layers):
        prefix = f"model.layers.{i}.mlp."
        weights.pop(prefix + "gate.weight")
        weights.pop(prefix + "expert_bias_steps")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            groups = []
            for start in range(0, config.num_experts, group_size):
                group = [weights.pop(f"{prefix}experts.{j}.{proj}.weight")
                         for j in range(start, start + group_size)]
                groups.append(torch.stack(group).mean(0))
            weights[f"{prefix}{proj}.weight"] = torch.cat(groups, dim=int(proj == "down_proj"))
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    # Construct real rotary buffers too. Meta-only buffers are not in state_dict.
    target.load_state_dict(weights, strict=True, assign=True)
    target.tie_weights()
    for name, buf in source.named_buffers():
        if name.endswith("expert_bias_steps") and int(name.split(".")[2]) < config.dense_prefix_layers:
            continue
        if target.get_buffer(name).is_meta:
            parent, _, attr = name.rpartition(".")
            setattr(target.get_submodule(parent), attr, buf.clone())
    if hasattr(target.model.rotary_emb, "original_inv_freq"):
        target.model.rotary_emb.original_inv_freq = target.model.rotary_emb.inv_freq
    return target.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check-packed",
        type=Path,
        help="Check an 8192-token CPU forward on the training cache",
    )
    args = parser.parse_args()
    if args.output and (len(args.configs) != 1 or args.output.exists()):
        parser.error("Saving requires one configuration and a new output directory")
    register_moe()
    tok = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.source,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    ).eval()
    if len(tok) != model.config.vocab_size:
        raise ValueError("Tokenizer size differs from checkpoint")
    ids = tok(
        "我们把画面和声音组合成一个视频。The quick brown fox. <|vision_start|><|video|><|vision_end|>",
        return_tensors="pt",
    ).input_ids
    with torch.no_grad():
        ref = model(ids, labels=ids, use_cache=False)
        for path in args.configs:
            cfg = AutoConfig.from_pretrained(path, local_files_only=True)
            new = widen(model, cfg)
            out = new(ids, labels=ids, use_cache=False)
            total, active = new.parameter_counts()
            print(
                json.dumps(
                    dict(
                        width=cfg.hidden_size,
                        total=total,
                        active=active,
                        tokens=ids.numel(),
                        old_loss=ref.loss.item(),
                        loss=out.loss.item(),
                        max_logit_error=(out.logits - ref.logits).abs().max().item(),
                    )
                ),
                flush=True,
            )
            if not torch.isfinite(out.loss):
                raise ValueError("Non-finite conversion loss")
            if cfg.dense_prefix_layers == model.config.dense_prefix_layers:
                torch.testing.assert_close(out.logits, ref.logits, atol=0.001, rtol=0.0001)
            if args.check_packed:
                from wispell.data import PackedTokenDataset

                sample = PackedTokenDataset(args.check_packed / "train", tok, 8192)[0]
                batch = {k: torch.tensor([v]) for k, v in sample.items()}
                if batch["input_ids"].shape != (1, 8192):
                    raise ValueError("Expected a full 8192-token sequence")
                result = new(**batch, use_cache=False)
                if not torch.isfinite(result.loss):
                    raise ValueError("Non-finite packed loss")
                print(
                    json.dumps(dict(tokens=8192, packed_loss=result.loss.item())),
                    flush=True,
                )
                del result
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=args.output.parent) as folder:
                    dest = Path(folder) / "model"
                    new.save_pretrained(dest)
                    tok.save_pretrained(dest)
                    # PackedTokenDataset checks the exact serialized tokenizer bytes.
                    shutil.copyfile(
                        args.source / "tokenizer.json", dest / "tokenizer.json"
                    )
                    dest.rename(args.output)
            del new


if __name__ == "__main__":
    main()
