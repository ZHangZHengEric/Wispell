import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from scripts.widen_wispell_moe import widen
from wispell.moe import register_moe, WispellMoeConfig


class WispellMicroTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_moe()

    def test_sizes(self):
        for width in (1024, 1536, 2048, 3072, 4096):
            path = (
                Path(__file__).resolve().parents[1]
                / "configs"
                / f"wispell-micro-{width}.json"
            )
            cfg = AutoConfig.from_pretrained(path, local_files_only=True)
            with torch.device("meta"):
                net = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
            self.assertEqual(cfg.hidden_size, width)
            self.assertEqual(cfg.num_experts, 20)
            self.assertEqual(cfg.num_expert_groups, 2)
            self.assertEqual(cfg.max_position_embeddings, 8192)
            full, active = net.parameter_counts()
            common = width * 16385 + 12 * (5 * width**2 // 2 + 22 * width + 128)
            dense = int(width == 4096)
            self.assertEqual(cfg.dense_prefix_layers, dense)
            self.assertEqual(
                (full, active),
                tuple(common - dense * width * 20 + ((12-dense)*n + dense*2)*3*width*768 for n in (20, 2)),
            )

    def test_width_transfer(self):
        torch.manual_seed(17)

        def config(k):
            return WispellMoeConfig(
                hidden_size=32 * k,
                num_hidden_layers=2,
                head_dim=8,
                num_attention_heads=4 * k,
                num_key_value_heads=2 * k,
                num_experts=4,
                num_expert_groups=2,
                intermediate_size=64,
                vocab_size=64,
                use_sliding_window=True,
                sliding_window=4,
                layer_types=["sliding_attention", "full_attention"],
                tie_word_embeddings=True,
                max_position_embeddings=32,
            )

        old = AutoModelForCausalLM.from_config(
            config(1), attn_implementation="sdpa"
        ).eval()
        old.model.layers[0].mlp.expert_bias_steps[1] = 12
        ids = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            ref = old(ids).logits
        for k in range(2, 9):
            new = widen(old, config(k))
            self.assertIs(new.lm_head.weight, new.model.embed_tokens.weight)
            gate = new.model.layers[0].mlp.experts[0].gate_proj.weight
            blocks = gate.detach().to(torch.bfloat16).split(old.config.hidden_size, dim=1)
            for i, block in enumerate(blocks):
                for j, other in enumerate(blocks[:i]):
                    self.assertFalse(torch.equal(block, other), f"identical BF16 input replicas {j} and {i} at k={k}")
            torch.testing.assert_close(new(ids).logits, ref, atol=2e-5, rtol=1e-4)
            with tempfile.TemporaryDirectory() as tmp:
                new.save_pretrained(tmp)
                from wispell.train import restore_router_buffers

                old_bias = new.model.layers[0].mlp.expert_bias_steps
                old_bias.zero_()
                restore_router_buffers(new, tmp)
                self.assertEqual(old_bias[1].item(), 12)
                loaded = AutoModelForCausalLM.from_pretrained(
                    tmp, attn_implementation="sdpa"
                )
                torch.testing.assert_close(
                    loaded(ids).logits, ref, atol=2e-5, rtol=1e-4
                )
            loaded.train()(ids, labels=ids).loss.backward()
            grad = loaded.model.embed_tokens.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            grad_blocks = grad.split(old.config.hidden_size, dim=1)
            for i, block in enumerate(grad_blocks):
                for other in grad_blocks[:i]:
                    self.assertFalse(torch.equal(block, other))
        # Collapse duplicate GQA groups without losing the widened residual stream.
        narrow = config(2)
        narrow.num_attention_heads = 4
        narrow.num_key_value_heads = 2
        wide = widen(old, config(2))
        for source in (old, wide):
            folded = widen(source, narrow)
            torch.testing.assert_close(folded(ids).logits, ref, atol=2e-5, rtol=1e-4)
            folded.train()(ids, labels=ids).loss.backward()
            self.assertGreater(folded.model.layers[0].self_attn.q_proj.weight.grad.norm().item(), 0)
        with torch.no_grad():
            wide.model.layers[0].self_attn.q_proj.weight[0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "distinct attention heads"):
            widen(wide, narrow)
        cfg = config(1)
        cfg.dense_prefix_layers = 1
        hybrid = widen(old, cfg).train()
        first, second = hybrid.model.layers
        self.assertFalse(hasattr(first.mlp, "experts"))
        self.assertTrue(hasattr(second.mlp, "experts"))
        hybrid(ids, labels=ids).loss.backward()
        self.assertGreater(first.mlp.down_proj.weight.grad.abs().sum().item(), 0)
        counts = hybrid.take_route_counts()
        self.assertEqual(tuple(counts.shape), (1, 3, 4))
        hybrid.update_expert_bias(counts[:, 1])
        with tempfile.TemporaryDirectory() as tmp:
            hybrid.save_pretrained(tmp)
            restored = AutoModelForCausalLM.from_pretrained(tmp, attn_implementation="sdpa")
            torch.testing.assert_close(hybrid.eval()(ids).logits, restored(ids).logits)
        bad = config(2)
        bad.num_experts = 8
        with self.assertRaisesRegex(ValueError, "num_experts"):
            widen(old, bad)

    def test_zero3_grouped(self):
        import json
        from types import SimpleNamespace
        from wispell.train import configure_moe_parallelism

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/zero3-micro.json").read_text())
        args = SimpleNamespace(
            fsdp=[], deepspeed=True, hf_deepspeed_config=SimpleNamespace(config=config)
        )
        configure_moe_parallelism(args, "grouped")
        with self.assertRaisesRegex(ValueError, "grouped"):
            configure_moe_parallelism(args, "eager")
        zero = config["zero_optimization"]
        self.assertEqual(zero["stage"], 3)
        self.assertTrue(zero["stage3_gather_16bit_weights_on_model_save"])
        del zero["leaf_module"]
        with self.assertRaisesRegex(ValueError, "RoutedMLP"):
            configure_moe_parallelism(args, "grouped")
        zero["stage"] = 2
        configure_moe_parallelism(args, "grouped")
