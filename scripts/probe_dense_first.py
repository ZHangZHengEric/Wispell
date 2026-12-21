"""Compare inherited routing with a same-active-width dense initialization on Nano."""

import sys
from pathlib import Path
from copy import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wispell.data import PackedTokenDataset
from wispell.moe import register_moe, Qwen3MLP


@torch.no_grad()
def main(source, data):
    register_moe()
    torch.cuda.set_per_process_memory_fraction(0.16)
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    validation = PackedTokenDataset(data / "validation", tok, 2048)
    net = (
        AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            attn_implementation="sdpa",
            dtype=torch.float32,
        )
        .eval()
        .cuda()
    )
    layer = net.model.layers[0]
    moe = layer.mlp
    assert moe.groups == 2
    dense = Qwen3MLP(copy(net.config)).cuda()
    for name, p in dense.named_parameters():
        groups = []
        for i in range(moe.groups):
            weights = [
                dict(ex.named_parameters())[name]
                for ex in moe.experts[
                    i * moe.experts_per_group : (i + 1) * moe.experts_per_group
                ]
            ]
            groups.append(torch.stack(weights).mean(0))
        p.copy_(torch.cat(groups, dim=1 if name == "down_proj.weight" else 0))

    class Dense(torch.nn.Module):
        def forward(self, x):
            return dense(x), None

    examples = [
        {k: torch.tensor([v], device="cuda") for k, v in validation[i * 13].items()}
        for i in range(32)
    ]
    for label, ffn in [("routed", moe), ("mean_dense", Dense())]:
        layer.mlp = ffn
        scores = torch.stack([net(**row, use_cache=False).loss for row in examples])
        print(
            label,
            scores.mean().item(),
            scores.std().item(),
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )
        if label == "routed":
            baseline = scores
        else:
            print("worse_sequences", int((scores > baseline).sum()), "of", len(scores))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
